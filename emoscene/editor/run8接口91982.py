# -*- coding: utf-8 -*-
"""v9.19.82 run8 编辑计划模型接口：轻量钩子式 LoRA 适配器 + 情感嵌入注入 + 结构化解析。

设计要点：
1. 与服务里已加载的 Qwen-Image-Edit-2509 text_encoder (Qwen2.5-VL) 共享同一份底座权重，
   无需 PeftModel 包装，不破坏 Parked 锁页换卡或 FP8Linear。
2. 适配器权重（196 层 rank-32 LoRA，bf16 约 155 MB）和 emo.pt（[8, 3584]）平时留在主机内存，
   仅在 run8 采样上下文内搬上显存，退出立即释放，常驻显存开销为 0。
3. 情感通道支持 8 维连续权重向量（单情感 one-hot 或多情感混合），与训练时 `w @ E` 一致。
"""
import contextlib
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image
from scipy import ndimage

RUN8_EMO = ['amusement', 'contentment', 'excitement', 'awe', 'sadness', 'anger', 'disgust', 'fear']
RUN8_EMO_ZH = dict(
    amusement='愉悦', contentment='满足', excitement='兴奋', awe='敬畏',
    sadness='悲伤', anger='愤怒', disgust='厌恶', fear='恐惧',
)
RUN8_ASP = ['surface', 'light', 'sky_weather_time', 'atmosphere_effect', 'decoration', 'prop', 'season_vegetation']
RUN8_KINDS = ['wall', 'ground', 'floor', 'furniture', 'ceiling', 'fence', 'path', 'window', 'door', 'facade']
RUN8_PH = '<|box_start|>'
RUN8_IMG_AREA = 200704
RUN8_SYSTEM = (
    "You plan edits to a photo's scene. Keep the place, layout, people and camera unchanged. "
    "For each of the 7 aspects write one line: keep, or the changes (replace, add). "
    "Surface changes name the existing surface they apply to."
)

DESCRIBE_TMPL = (
    'You annotate photographs of places for an image-editing dataset.\n'
    'In this picture ONE thing is shown in full colour and outlined in red; everything else is darkened. '
    'That thing is "%s". Describe ONLY it. Ignore every darkened object, however large.\n'
    'Write plain factual English about what is visible. No emotion, mood or judgement words (cozy, cheerful, eerie, '
    'gloomy, abandoned, neglected, messy, beautiful, majestic): write the visible evidence instead (peeling paint, '
    'water stains, weeds in the cracks). Never describe the photograph\'s overall colour grading. Never write about '
    'what is absent.\n'
    '- "structure": ONE sentence naming the outlined thing, its parts and where it sits, with no colour and no '
    'material. End it with ", seen at eye level."\n'
    '- "surface_kind": one of %s -- the category of the outlined thing\'s own surface.\n'
    '- "surface_text": that surface\'s own visible colour, pattern or print, material, texture and condition, as '
    'short comma-separated phrases.\n'
    'Both fields must be about the outlined thing itself. Write what you actually see; do not reuse wording from '
    'these instructions.\n'
    'Answer with JSON only: {"structure": "...", "surface_kind": "...", "surface_text": "..."}'
)

_Q = r'"([^"]*)"'
_ACT = re.compile(rf'replace ((?:{_Q})(?: / {_Q})*) -> {_Q}|add {_Q}')

# 提示可能引入“非纯表面”物件的关键词（只提示不拦截，方便用户筛选）
_OBJ_WARN_RE = re.compile(
    r'\b(debris|rubble|toys?|stuffed with|scattered|litter|trash|garbage|clutter|piles? of|'
    r'bottles?|boxes?|papers?|clothing|furniture|weeds?|leaves|branches|broken pieces)\b',
    re.I,
)


def resize_run8_image(img: Image.Image) -> Image.Image:
    """与 s4_E_train.load_image 完全一致的缩放规则（面积 ~200704，28 倍数）。"""
    img = img.convert('RGB')
    w, h = img.size
    s = math.sqrt(RUN8_IMG_AREA / max(1, w * h))
    nw = max(28, round(w * s / 28) * 28)
    nh = max(28, round(h * s / 28) * 28)
    return img.resize((nw, nh), Image.Resampling.BICUBIC)


def make_focus_image(img_u8: np.ndarray, mask: np.ndarray, pad: float = 0.06) -> tuple[Image.Image, float]:
    """按掩码压暗背景并用红框标出目标，裁剪到目标外接框附近。"""
    h0, w0 = mask.shape
    out = img_u8.astype(np.float32).copy()
    out[~mask] *= 0.30
    edge = mask & ~ndimage.binary_erosion(mask, iterations=3)
    out[edge] = (235, 40, 40)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), 0.0
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    py, px = int((y1 - y0) * pad), int((x1 - x0) * pad)
    y0, y1 = max(0, y0 - py), min(h0, y1 + py)
    x0, x1 = max(0, x0 - px), min(w0, x1 + px)
    return Image.fromarray(np.clip(out[y0:y1, x0:x1], 0, 255).astype(np.uint8)), float(mask.mean())


def build_user_text(structure: str, surfaces: list[dict], elements: list[dict],
                    with_table: bool = True, max_table: int = 20) -> str:
    """与 s4_E_prep.user_text 逐字一致的输入拼装。"""
    sf_parts = []
    for x in (surfaces or [])[:12]:
        t = str(x.get('target', '')).strip()
        k = str(x.get('kind', 'other_surface')).strip().replace('_', ' ')
        if t:
            sf_parts.append(f'{t} ({k})')
    sf = ', '.join(sf_parts) or '(none)'
    if with_table:
        el_lines = []
        for e in (elements or [])[:max_table]:
            asp = str(e.get('aspect', e.get('方面', 'surface'))).strip()
            txt = str(e.get('text', '')).strip()
            if txt:
                el_lines.append(f'- {asp}: {txt}')
        tab = '\n'.join(el_lines) or '(none)'
    else:
        tab = 'not given'
    st = (structure or '').strip() or 'A surface, seen at eye level.'
    return f'Structure: {st}\nSurfaces: {sf}\nCurrent elements by aspect:\n{tab}\nTarget: {RUN8_PH}\nWrite the plan.'


def parse_run8_plan(text: str) -> tuple[dict, int, dict]:
    """解析 run8 7 行输出 -> (aspects_dict, fail_count, raw_lines_dict)。"""
    got, fail, lines = {}, 0, {}
    for ln in (text or '').split('\n'):
        m = re.match(r'^([a-z_]+): (.*)$', ln.strip())
        if m and m.group(1) in RUN8_ASP and m.group(1) not in lines:
            lines[m.group(1)] = m.group(2).strip()
    for a in RUN8_ASP:
        if a not in lines:
            fail += 1
            got[a] = []
            continue
        body = lines[a]
        if body == 'keep':
            got[a] = []
            continue
        acts, pos, ok = [], 0, True
        while pos < len(body):
            m = _ACT.match(body, pos)
            if not m:
                ok = False
                break
            g = m.group(0)
            if g.startswith('replace'):
                acts.append(dict(action='replace', text=m.group(4), olds=re.findall(_Q, m.group(1))))
            else:
                acts.append(dict(action='add', text=m.group(5), olds=[]))
            pos = m.end()
            if body.startswith('; ', pos):
                pos += 2
        if ok:
            got[a] = acts
        else:
            fail += 1
            got[a] = []
    return got, fail, lines


def strip_surface_prefix(text: str, target_names: list[str] | None = None) -> str:
    """把 'the wall: solid beige paint...' 剥去表面名前缀，便于直接喂给二维编辑器。"""
    s = (text or '').strip()
    for nm in (target_names or []):
        n = nm.strip()
        if n and s.lower().startswith(n.lower() + ':'):
            return s[len(n) + 1:].strip()
    m = re.match(r'^(?:the\s+)?[a-z][a-z0-9 _-]{1,32}:\s*(.+)$', s, re.I)
    if m:
        return m.group(1).strip()
    return s


def surface_warnings(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in _OBJ_WARN_RE.finditer(text or '')})


def normalize_emo_weights(emotions: dict | str | None) -> tuple[list[float], dict]:
    """把单情感字符串或 {emo: weight} 映射成 RUN8_EMO 顺序的归一化 8 维向量。"""
    w = [0.0] * len(RUN8_EMO)
    if isinstance(emotions, str):
        e = emotions.strip().lower()
        if e in RUN8_EMO:
            w[RUN8_EMO.index(e)] = 1.0
    elif isinstance(emotions, dict):
        for i, e in enumerate(RUN8_EMO):
            try:
                v = float(emotions.get(e, 0.0) or 0.0)
            except Exception:
                v = 0.0
            if v > 0:
                w[i] = v
    tot = sum(w)
    if tot <= 0:
        w[1] = 1.0  # contentment fallback
        tot = 1.0
    w = [x / tot for x in w]
    return w, {e: round(v, 4) for e, v in zip(RUN8_EMO, w) if v > 1e-4}


def summarize_samples(samples: list[dict], target_names: list[str] | None = None) -> dict:
    """对多次采样的结果做聚合：抽取 surface 候选、计算词重合度与 Medoid 代表项。"""
    raw_cands = []  # (clean_text, seed_idx, action, raw_surface_line)
    keep_n = 0
    for idx, smp in enumerate(samples):
        surf_acts = smp.get('aspects', {}).get('surface', [])
        surf_line = smp.get('lines', {}).get('surface', '')
        if not surf_acts:
            if surf_line == 'keep' or not surf_line:
                keep_n += 1
            else:
                # 兜底正则，兼容格式微偏的行
                qs = re.findall(r'->\s*"([^"]*)"', surf_line) or re.findall(r'add\s+"([^"]*)"', surf_line)
                if not qs:
                    keep_n += 1
                for q in qs:
                    c = strip_surface_prefix(q, target_names)
                    if c:
                        raw_cands.append((c, idx, 'replace', surf_line))
        else:
            for act in surf_acts:
                c = strip_surface_prefix(act.get('text', ''), target_names)
                if c:
                    raw_cands.append((c, idx, act.get('action', 'replace'), surf_line))

    def toks(x: str) -> set[str]:
        return set(re.findall(r'[a-z]+', x.lower()))

    # 按清洗后的文本合并完全相同候选，同时计算与全体候选的平均 Jaccard 重合度
    grouped = {}
    all_toks = [toks(c) for c, _, _, _ in raw_cands]
    for i, (c, sidx, act, _) in enumerate(raw_cands):
        key = c.lower()
        if key not in grouped:
            grouped[key] = dict(text=c, seeds=[], actions=[], indices=[])
        if sidx not in grouped[key]['seeds']:
            grouped[key]['seeds'].append(sidx)
        grouped[key]['actions'].append(act)
        grouped[key]['indices'].append(i)

    candidates = []
    for g in grouped.values():
        ti = toks(g['text'])
        if len(all_toks) > 1:
            overlap = sum(len(ti & tj) / max(1, len(ti | tj)) for tj in all_toks) / len(all_toks)
        else:
            overlap = 1.0
        candidates.append(dict(
            text=g['text'],
            votes=len(g['seeds']),
            seeds=g['seeds'],
            action=g['actions'][0],
            coherence=round(float(overlap), 3),
            warnings=surface_warnings(g['text']),
            recommended=False,
        ))

    candidates.sort(key=lambda x: (-x['votes'], -x['coherence'], len(x['warnings']), x['text']))
    chosen = None
    if candidates:
        # 优先选票数/词重合度最高项；若首项有非表面词且有纯表面高分项，仍标主 medoid，前端提示差异
        candidates[0]['recommended'] = True
        chosen = candidates[0]['text']

    return dict(
        total_seeds=len(samples),
        active_seeds=len(samples) - keep_n,
        keep_seeds=keep_n,
        candidates=candidates,
        recommended=chosen,
    )


class Run8Adapter:
    """通过前向钩子在已有 Qwen2.5-VL 上按需开关 run8 LoRA 与情感嵌入，常驻显存 0。"""

    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir = Path(ckpt_dir)
        self.loaded = False
        self.cpu_ab: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.cpu_E: torch.Tensor | None = None
        self.scale = 1.0
        self.active = False
        self.gpu_ab: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.gpu_E: torch.Tensor | None = None
        self.w: torch.Tensor | None = None
        self.ph_id: int | None = None
        self._attached_te = None
        self._handles = []

    def available(self) -> bool:
        return (self.ckpt_dir / 'adapter_model.safetensors').exists() and (self.ckpt_dir / 'emo.pt').exists()

    def load_cpu(self):
        if self.loaded:
            return
        from safetensors.torch import load_file
        cfg = json.loads((self.ckpt_dir / 'adapter_config.json').read_text())
        self.scale = float(cfg.get('lora_alpha', 32)) / float(cfg.get('r', 32))
        sd = load_file(str(self.ckpt_dir / 'adapter_model.safetensors'))
        pairs = {}
        for k, v in sd.items():
            clean = k.replace('base_model.model.', '')
            if clean.endswith('.lora_A.weight'):
                mod = clean[:-len('.lora_A.weight')]
                pairs.setdefault(mod, {})['A'] = v.to(torch.bfloat16).contiguous()
            elif clean.endswith('.lora_B.weight'):
                mod = clean[:-len('.lora_B.weight')]
                pairs.setdefault(mod, {})['B'] = v.to(torch.bfloat16).contiguous()
        self.cpu_ab = {m: (d['A'], d['B']) for m, d in pairs.items() if 'A' in d and 'B' in d}
        self.cpu_E = torch.load(self.ckpt_dir / 'emo.pt', map_location='cpu').float().contiguous()
        self.loaded = True

    def detach(self):
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []
        self._attached_te = None

    def attach(self, te, tokenizer):
        self.load_cpu()
        if self._attached_te is te and self._handles:
            return
        self.detach()
        self.ph_id = tokenizer.convert_tokens_to_ids(RUN8_PH)
        mods = dict(te.named_modules())
        matched = 0
        for name in self.cpu_ab:
            mod = mods.get(name)
            if mod is None:
                continue
            matched += 1

            def _make(nm):
                def _hook(_mod, inp, out):
                    if not self.active:
                        return out
                    A, B = self.gpu_ab[nm]
                    x = inp[0]
                    d = Fn.linear(Fn.linear(x.to(A.dtype), A), B)
                    return out + (d * self.scale).to(out.dtype)
                return _hook

            self._handles.append(mod.register_forward_hook(_make(name)))

        def _emb_hook(_mod, inp, out):
            if not self.active or self.w is None or self.gpu_E is None:
                return out
            mask = inp[0] == self.ph_id
            if not mask.any():
                return out
            out = out.clone()
            idx = mask.nonzero()[:, 0]
            out[mask] = torch.matmul(self.w[idx], self.gpu_E).to(out.dtype)
            return out

        self._handles.append(te.get_input_embeddings().register_forward_hook(_emb_hook))
        if matched != len(self.cpu_ab):
            raise RuntimeError(f'run8 LoRA 仅匹配到 {matched}/{len(self.cpu_ab)} 层')
        self._attached_te = te

    @contextlib.contextmanager
    def using(self, dev: torch.device, w_vec: torch.Tensor):
        self.load_cpu()
        self.gpu_ab = {k: (a.to(dev, non_blocking=True), b.to(dev, non_blocking=True)) for k, (a, b) in self.cpu_ab.items()}
        self.gpu_E = self.cpu_E.to(dev, non_blocking=True)
        self.w = w_vec.to(dev, dtype=torch.float32)
        self.active = True
        try:
            yield
        finally:
            self.active = False
            self.w = None
            self.gpu_ab = {}
            self.gpu_E = None
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
