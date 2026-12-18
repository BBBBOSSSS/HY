"""v9.19.82. Text-directed local surface editing on an HY cloud.
SAM3 masks, Qwen edits, registration and constrained child-splat appearance fitting.
The service listens on loopback. Use the EmoScene launcher to set up the workspace.
"""
import os, sys, json, time, threading, queue, uuid, traceback, gc, math, re, base64, io
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as Fn
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
V = HERE.parent
RUN = Path(os.environ["EMOSCENE_JOBS"]); WEB = HERE; JOBS = RUN / '作业'; SCN = RUN / '场景'; LOGD = RUN / '日志'
RUN8_DIR = RUN / 'run8'; RUN8_HIST = RUN8_DIR / '历史'
for d in (JOBS, SCN, LOGD, RUN8_DIR, RUN8_HIST): d.mkdir(parents=True, exist_ok=True)

from common91942 import load_ply, save_ply, xyz_of, scales_of, quats_of, opacity_of, MODELS, QWEN, read_json  # noqa: E402
from 场景表91942 import SCENES                                                                                   # noqa: E402
from compare import camera_for, fitted_data                                                                         # noqa: E402
from run8接口91982 import (Run8Adapter, RUN8_EMO, RUN8_ASP, RUN8_KINDS, RUN8_SYSTEM, DESCRIBE_TMPL,                # noqa: E402
                           build_user_text, parse_run8_plan, summarize_samples, normalize_emo_weights,
                           resize_run8_image, make_focus_image)

NO_GPU = os.environ.get('V91982_NO_GPU', '0') == '1'
if NO_GPU:
    rasterization = None
    AUX = torch.device('cpu'); SINGLE = True; TR = AUX; TR2 = None
else:
    from gsplat.rendering import rasterization                                                                      # noqa: E402
    AUX = torch.device('cuda:0')     # planner/text encoder, SAM3, CogAff, the 3D cloud
    SINGLE = torch.cuda.device_count() == 1
    TR = AUX if SINGLE else torch.device('cuda:1')   # Qwen-Image-Edit transformer (FP8) + VAE
    TR2 = None  # Keep a single transformer in this profile.
RUN8_SEEDS = int(os.environ.get('V91982_RUN8_SEEDS', '6'))   # run8 samples per named thing
RUN8_K = int(os.environ.get('V91982_RUN8_K', '3'))           # candidates edited in 2D and read by CogAff
RUN8_CKPT = Path(os.environ["RUN8_CKPT"])
# one card (12-11: only GPU3 free): the transformer (FP8, 19 GiB) and the planner (bf16, 16.6 GiB) take turns on it;
# the idle one waits in page-locked host memory (Parked).
LORA = MODELS / 'Qwen-Image-Lightning/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors'
IDLE_MIN = float(os.environ.get('V91982_IDLE_MIN', '30'))     # idle -> the card is emptied (single card: models stay pinned in host RAM)
DROP_MIN = float(os.environ.get('V91982_DROP_MIN', '240'))    # idle -> the host copies go too (next load ~50 s)
PORT = int(os.environ.get('V91982_PORT', '8792'))
C0 = .28209479177387814
EMOS = ['amusement', 'awe', 'contentment', 'excitement', 'anger', 'disgust', 'fear', 'sadness']
EMO_ZH = dict(amusement='愉悦', awe='敬畏', contentment='满足', excitement='兴奋', anger='愤怒', disgust='厌恶',
              fear='恐惧', sadness='悲伤')
W0, H0 = 1248, 720                     # anchor (same aspect as the 832x480 HY cameras, x1.5)
GEN_W, GEN_H = 1344, 768               # Qwen's own size for 1248x720
FW, FH, FFOV, NFR = 832, 480, 90., 16  # walk-through frames
if not NO_GPU:
    torch.backends.cuda.matmul.allow_tf32 = True


def log(*a):
    line = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    print(line, flush=True)
    with open(LOGD / '服务.log', 'a') as f: f.write(line + '\n')


def wjson(p, obj):
    p = Path(p); tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1)); tmp.replace(p)


def save_jpg(a, p, q=90):
    a = np.asarray(a)
    if a.dtype != np.uint8: a = (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    Image.fromarray(a).save(p, quality=q)


def u8(t):
    return (t.detach().clamp(0, 1).cpu().numpy() * 255 + .5).astype(np.uint8)


# ================================================================================================================
# 3D: cloud, cameras, renders
# ================================================================================================================
class Cloud:
    def __init__(self, ply):
        d = load_ply(ply); self.ply = Path(ply); self.N = len(d)
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=AUX)
        rest = sorted((n for n in d.dtype.names if n.startswith('f_rest')), key=lambda s: int(s.rsplit('_', 1)[1]))
        dc = np.stack([d[f'f_dc_{i}'] for i in range(3)], 1)[:, None]
        col = np.concatenate([dc, np.stack([d[n] for n in rest], 1).reshape(len(d), 3, -1).transpose(0, 2, 1)], 1) \
            if rest else dc
        self.xyz = xyz_of(d); self.scl = scales_of(d)
        self.means, self.quats, self.scales = t(self.xyz), t(quats_of(d)), t(self.scl)
        self.op = t(opacity_of(d)); self.col = t(col); self.sh = int(round(math.sqrt(col.shape[1]))) - 1
        del d

    def render(self, c2w, k, w, h, colors=None, depth=False):
        vm = torch.as_tensor(np.linalg.inv(c2w), dtype=torch.float32, device=AUX)[None]
        kk = torch.as_tensor(k, dtype=torch.float32, device=AUX)[None]
        o, al, _ = rasterization(self.means, self.quats, self.scales, self.op, self.col if colors is None else colors,
                                 vm, kk, int(w), int(h), sh_degree=self.sh, near_plane=.01, far_plane=1e10,
                                 render_mode='RGB+ED' if depth else 'RGB', rasterize_mode='antialiased')
        return o[0], al[0, ..., 0]

    def colors_with(self, E, dc):
        col = self.col.clone(); col[E, 0, :] = dc; return col


def rot(axis, th):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * np.matmul(K, K)


class Scene:
    """One HY world: frozen cloud, the front anchor camera (panorama_L00_A0000, the HY input-photo direction),
    the walk-through path inside the anchor frustum, the visible-surface window per row, cached 'before' renders."""

    def __init__(self, name):
        t0 = time.time()
        cfg = SCENES[name]; world = Path(cfg['world'])
        self.name, self.emotion0 = name, cfg['emotion']
        self.src, self.T = fitted_data(world / 'gs_result', cfg['step'])
        self.cams = read_json(world / 'scene/gs_data/cameras.json')
        self.cloud = Cloud(self.src)
        front = 'panorama_L00_A0000' if 'panorama_L00_A0000' in self.cams else \
            sorted(n for n in self.cams if n.startswith('panorama_'))[0]
        c, k = self.pose(front)
        s = W0 / 832.
        self.c0 = c; self.k0 = k.copy(); self.k0[:2] *= s; self.k0[2] = [0, 0, 1]
        self.dir = SCN / name; self.dir.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            o, al = self.cloud.render(self.c0, self.k0, W0, H0, depth=True)
        self.before = o[..., :3].clamp(0, 1).contiguous(); D = o[..., 3].cpu().numpy(); A = al.cpu().numpy()
        save_jpg(u8(self.before), self.dir / '前_锚点.jpg', 92)
        Image.fromarray(u8(self.before)).save(self.dir / '前_锚点.png')
        # rows on a visible surface of the anchor: projection inside the frame, depth within a window around the HY depth
        v = np.matmul(self.cloud.xyz - self.c0[:3, 3], self.c0[:3, :3]); z = v[:, 2]; zz = np.maximum(z, 1e-6)
        u = v[:, 0] / zz * self.k0[0, 0] + self.k0[0, 2]; q = v[:, 1] / zz * self.k0[1, 1] + self.k0[1, 2]
        inb = (z > .02) & (u >= 0) & (u < W0) & (q >= 0) & (q < H0)
        self.ui = np.clip(np.floor(u), 0, W0 - 1).astype(np.int32); self.qi = np.clip(np.floor(q), 0, H0 - 1).astype(np.int32)
        Dv = D[self.qi, self.ui]; Av = A[self.qi, self.ui]
        rel = np.where((Av > .3) & (Dv > 0), (z - Dv) / np.maximum(Dv, 1e-6), np.inf)
        self.win = inb & (rel >= -.25) & (rel <= .06)
        self.depth_med = float(np.median(D[A > .5])) if (A > .5).any() else 1.
        self.D, self.A = D, A; self._pts = None
        # walk-through path: yaw +-15 deg and a short dolly, all inside the anchor's 120 deg frustum
        up = -self.c0[:3, 1]; fwd = self.c0[:3, 2] - up * np.dot(self.c0[:3, 2], up); fwd /= np.linalg.norm(fwd)
        fx = FW / 2 / math.tan(math.radians(FFOV / 2))
        self.kf = np.array([[fx, 0, FW / 2], [0, fx, FH / 2], [0, 0, 1.]])
        self.path = []
        for i in range(NFR):
            ph = 2 * math.pi * i / NFR
            Rr = rot(up, math.radians(15) * math.sin(ph))
            cc = np.eye(4); cc[:3, :3] = np.matmul(Rr, self.c0[:3, :3])
            cc[:3, 3] = self.c0[:3, 3] + fwd * (.5 - .5 * math.cos(ph)) * .12 * self.depth_med
            self.path.append(cc)
        with torch.inference_mode():
            for i, cc in enumerate(self.path):
                save_jpg(u8(self.cloud.render(cc, self.kf, FW, FH)[0]), self.dir / f'前_帧_{i:02d}.jpg', 85)
        self.E0 = np.nonzero(self.win)[0]
        self.seg_cache = None
        log('scene %s ready: %d rows, window %d rows, depth med %.2f, %.1fs' % (
            name, self.cloud.N, int(self.win.sum()), self.depth_med, time.time() - t0))

    def points(self):
        """World point of every anchor pixel's rendered depth, (H, W, 3)."""
        if self._pts is None:
            fx, fy, cx, cy = self.k0[0, 0], self.k0[1, 1], self.k0[0, 2], self.k0[1, 2]
            uu, qq = np.meshgrid(np.arange(W0) + .5, np.arange(H0) + .5)
            ray = np.stack([(uu - cx) / fx, (qq - cy) / fy, np.ones_like(uu)], -1)
            self._pts = (self.c0[:3, 3] + np.matmul(ray * self.D[..., None], self.c0[:3, :3].T)).astype(np.float32)
        return self._pts

    def pose(self, n):
        row = self.cams[n]
        return camera_for(np.linalg.inv(row['extrinsic']), self.T), np.asarray(row['intrinsic'], dtype=float)


SPLIT_TGT, SPLIT_NMAX = .8, 6       # v1 split (jobs before 12-11 11:40): child size target in anchor px, max per axis
SPLIT_AXES = 'two'                  # 'two' = the two larger axes; 'screen' = every axis by its on-screen extent
# per-edit split (12-11 blur fix): every axis by its on-screen extent, the finest child size on the ladder whose child
# count fits the budget -- a small near object (bench) gets .5 px, a whole wall stays coarser
SPLIT_LADDER = (.5, .6, .7, .8, 1., 1.25, 1.6, 2., 3.)
SPLIT_NMAX2 = 16
CHILD_BUDGET = int(os.environ.get('V91982_CHILD_BUDGET', 2_000_000))


def _axes(cl, c0, k0, E0):
    from common91942 import quat2mat
    q = cl.quats[torch.as_tensor(E0, device=AUX)].cpu().numpy().astype(float)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    Rm = quat2mat(q); sc_ = cl.scl[E0]
    rel = cl.xyz[E0] - c0[:3, 3]
    z = np.maximum(np.matmul(rel, c0[:3, :3])[:, 2], 1e-6)
    sig = sc_ * k0[0, 0] / z[:, None]                                   # 3D extent in anchor px
    d = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-9)
    ext = sig * np.sqrt(np.clip(1 - np.einsum('mia,mi->ma', Rm, d) ** 2, 0, 1))   # ON-SCREEN extent per axis
    return q, Rm, sc_, sig, ext


def split_n(cl, c0, k0, E0, tgt, nmax, axes, geo=None):
    q, Rm, sc_, sig, ext = geo if geo is not None else _axes(cl, c0, k0, E0)
    if axes == 'screen':
        return np.clip(np.ceil(ext / tgt), 1, nmax).astype(int)
    order = np.argsort(sc_, 1); ar = np.arange(len(E0)); n = np.ones_like(sig, dtype=int)
    for j in (1, 2):
        ax = order[:, j]; n[ar, ax] = np.clip(np.ceil(sig[ar, ax] / tgt), 1, nmax).astype(int)
    return n


def build_children(cl, c0, k0, E0, tgt=None, nmax=None, axes=None, with_col=True):
    """Surface subdivision of rows E0.  Row r is split along local axis a into n_a children (split_n); child std
    1.2 sigma / n, spacing keeps the parent's variance, opacity keeps the parent's total weight (thin-layer match), so
    with the parent's colour the split renders the original at ~37 dB.  'two' (v1) splits only the two larger axes, which
    leaves blob-shaped splats near the camera 2-6 px wide on screen along the third axis (細分診断: near bench hf .28);
    'screen' splits every axis by its on-screen extent (hf .62 at .5 px).  Children of a row are consecutive and rows
    keep their relative order, so dropping rows from E0 == dropping their children (patches rely on this)."""
    tgt = SPLIT_TGT if tgt is None else tgt; nmax = SPLIT_NMAX if nmax is None else nmax
    axes = SPLIT_AXES if axes is None else axes
    geo = _axes(cl, c0, k0, E0); q, Rm, sc_, _, _ = geo
    n = split_n(cl, c0, k0, E0, tgt, nmax, axes, geo)
    op = cl.op[torch.as_tensor(E0, device=AUX)].cpu().numpy().astype(float)
    P, Sx, Qq, O, par = [], [], [], [], []
    for key in np.unique(n, axis=0):
        idx = np.nonzero(np.all(n == key, 1))[0]
        grids = [((np.arange(k) - (k - 1) / 2.) if k > 1 else np.zeros(1)) for k in key]
        offs = np.stack(np.meshgrid(*grids, indexing='ij'), -1).reshape(-1, 3)
        s_ = sc_[idx].copy(); a_ = np.zeros_like(s_); fac = np.ones(len(idx))
        for ax in range(3):
            k = key[ax]
            if k > 1:
                child = 1.2 * s_[:, ax] / k
                a_[:, ax] = np.sqrt(np.maximum(s_[:, ax] ** 2 - child ** 2, 0) * 12 / (k * k - 1))
                fac *= s_[:, ax] / (k * child); s_[:, ax] = child
        K = len(offs)
        world = cl.xyz[E0[idx]][:, None, :] + np.einsum('mij,mkj->mki', Rm[idx], offs[None] * a_[:, None, :])
        P.append(world.reshape(-1, 3)); Sx.append(np.repeat(s_, K, 0)); Qq.append(np.repeat(q[idx], K, 0))
        O.append(np.repeat(np.clip(op[idx] * np.minimum(fac, 1), 1e-4, .999), K, 0)); par.append(np.repeat(idx, K))
    t = lambda a: torch.as_tensor(np.ascontiguousarray(np.concatenate(a)), dtype=torch.float32, device=AUX)
    par = torch.as_tensor(np.concatenate(par), dtype=torch.long, device=AUX)
    out = dict(means=t(P), scales=t(Sx), quats=t(Qq), op=t(O), par=par)
    if with_col: out['col'] = cl.col[torch.as_tensor(E0, device=AUX)][par].contiguous()
    return out


def pick_split(sc, rows):
    """Finest ladder child size whose 'screen' split of these rows stays within CHILD_BUDGET children."""
    geo = _axes(sc.cloud, sc.c0, sc.k0, sc.E0[rows])
    for t in SPLIT_LADDER:
        cnt = int(split_n(sc.cloud, sc.c0, sc.k0, sc.E0[rows], t, SPLIT_NMAX2, 'screen', geo).prod(1).sum())
        if cnt <= CHILD_BUDGET: return t, cnt
    return SPLIT_LADDER[-1], cnt


# ---- surface state = list of patches ----------------------------------------------------------------------------
# patch: rows (window-local int64), tgt / nmax / axes (its split), dc (children's solved f_dc, build order, AUX float32).
# A later patch overrides earlier ones on shared rows; every row in no patch is the HY row, byte-identical.
_CH = {}


def patch_children(sc, p):
    import hashlib
    key = (sc.name, hashlib.sha1(np.ascontiguousarray(p['rows']).tobytes()).hexdigest(), p['tgt'], p['nmax'], p['axes'])
    if key not in _CH:
        while len(_CH) >= 6: _CH.pop(next(iter(_CH)))
        _CH[key] = build_children(sc.cloud, sc.c0, sc.k0, sc.E0[p['rows']], p['tgt'], p['nmax'], p['axes'], with_col=False)
    return _CH[key]


def drop_rows(sc, p, drop):
    """The patch without the rows marked in `drop` (window-local bool) -- None if nothing is left."""
    keep = ~drop[p['rows']]
    if keep.all(): return p
    if not keep.any(): return None
    kc = torch.as_tensor(keep, device=AUX)[patch_children(sc, p)['par']]
    return dict(p, rows=p['rows'][keep], dc=p['dc'][kc])


_DET = {}


def detail_layer(sc):
    """v19 细节重建层（可选）: <world>/detail.npz，零空间行的细分子点，全部是加性的 —— 不改任何基础行。"""
    if sc.name in _DET: return _DET[sc.name]
    f = Path(SCENES[sc.name]['world']) / 'detail.npz'
    if not f.exists(): _DET[sc.name] = None; return None
    z = np.load(f)
    t = lambda a, d: torch.as_tensor(np.ascontiguousarray(a), dtype=d, device=AUX)
    det = dict(rows=z['rows'].astype(np.int64), means=t(z['means'], torch.float32), quats=t(z['quats'], torch.float32),
               scales=t(z['scales'], torch.float32), op=t(z['op'], torch.float32), col=t(z['col'], torch.float32))
    _DET[sc.name] = det
    return det


class StateCloud:
    """What a state renders: every HY row in no patch, plus each patch's children with their solved colours."""

    def __init__(self, sc, patches):
        cl = sc.cloud
        keep = torch.ones(cl.N, dtype=torch.bool, device=AUX)
        for p in patches: keep[torch.as_tensor(sc.E0[p['rows']], device=AUX)] = False
        self.nfix = int(keep.sum()); self.sh = cl.sh
        M_, Q_, S_, O_, C_, G_ = [cl.means[keep]], [cl.quats[keep]], [cl.scales[keep]], [cl.op[keep]], [cl.col[keep]], []
        self.ranges = []; off = self.nfix
        for p in patches:
            ch = patch_children(sc, p)
            g = torch.as_tensor(sc.E0[p['rows']], device=AUX)[ch['par']]          # global parent row of each child
            col = cl.col[g].clone()
            if p.get('dc') is not None: col[:, 0, :] = p['dc']
            M_.append(ch['means']); Q_.append(ch['quats']); S_.append(ch['scales']); O_.append(ch['op']); C_.append(col)
            G_.append(g); self.ranges.append((off, off + len(g))); off += len(g)
        # v19 细节重建层：基础行全部保留，追加零空间的细分子点；被编辑补丁接管的行整行跳过（编辑颜色优先）
        det = detail_layer(sc)
        if det is not None:
            gd = torch.as_tensor(det['rows'].astype(np.int64), device=AUX)   # 全云行号（零空间行多数不在锚点窗口里）
            okd = keep[gd]                      # 被补丁接管的父行：它的子点由补丁自己细分，重建层跳过
            # 父层按 FILL 变淡：父行都在零空间里（主视角权重为 0），改不透明度不影响锚点
            upar = torch.unique(gd[okd])
            op_mod = cl.op.clone(); op_mod[upar] = cl.op[upar] * float(det.get('fill', 1.))
            O_[0] = op_mod[keep]
            M_.append(det['means'][okd]); Q_.append(det['quats'][okd]); S_.append(det['scales'][okd])
            O_.append(det['op'][okd]); C_.append(det['col'][okd]); G_.append(gd[okd])
            self.ndet = int(okd.sum())
        self.means, self.quats, self.scales = torch.cat(M_), torch.cat(Q_), torch.cat(S_)
        self.op, self.col = torch.cat(O_), torch.cat(C_); self.N = len(self.means)
        self.cparent = torch.cat(G_) if G_ else torch.zeros(0, dtype=torch.long, device=AUX)

    render = Cloud.render
    colors_with = Cloud.colors_with


_g = torch.arange(11, device=AUX) - 5.
_g = torch.exp(-(_g ** 2) / (2 * 1.5 ** 2)); _g = _g / _g.sum()
WIN = (_g[:, None] * _g[None, :]).expand(3, 1, 11, 11).contiguous()


def ssim(a, b):
    A = a.permute(2, 0, 1)[None]; B = b.permute(2, 0, 1)[None]
    mA = Fn.conv2d(A, WIN, padding=5, groups=3); mB = Fn.conv2d(B, WIN, padding=5, groups=3)
    sAA = Fn.conv2d(A * A, WIN, padding=5, groups=3) - mA * mA
    sBB = Fn.conv2d(B * B, WIN, padding=5, groups=3) - mB * mB
    sAB = Fn.conv2d(A * B, WIN, padding=5, groups=3) - mA * mB
    c1, c2 = .01 ** 2, .03 ** 2
    return (((2 * mA * mB + c1) * (2 * sAB + c2)) / ((mA ** 2 + mB ** 2 + c1) * (sAA + sBB + c2))).mean()


AXES_CODE = {'two': 0, 'screen': 1}


def save_state(path, patches, base_jid):
    kw = dict(fmt=2, n=len(patches), base=base_jid or '')
    for i, p in enumerate(patches):
        kw[f'p{i}_rows'] = p['rows'].astype(np.int32); kw[f'p{i}_dc'] = p['dc'].cpu().numpy().astype(np.float16)
        kw[f'p{i}_meta'] = np.array([p['tgt'], p['nmax'], AXES_CODE[p['axes']]], np.float64)
    np.savez_compressed(path, **kw)


def load_state(sc, jid):
    """A finished job's cumulative surface state as a list of patches (v1 files -> one 'two' patch).  None if the file
    does not fit this scene."""
    z = np.load(JOBS / jid / '颜色.npz')
    inv = {v: k for k, v in AXES_CODE.items()}
    if 'fmt' in z.files and int(z['fmt']) == 2:
        ps = []
        for i in range(int(z['n'])):
            m = z[f'p{i}_meta']
            ps.append(dict(rows=z[f'p{i}_rows'].astype(np.int64), tgt=float(m[0]), nmax=int(m[1]), axes=inv[int(m[2])],
                           dc=torch.as_tensor(z[f'p{i}_dc'].astype(np.float32), device=AUX)))
    else:
        if len(z['selp']) != len(sc.E0) or [float(x) for x in z['split']] != [.8, 6]: return None
        ps = [dict(rows=np.nonzero(z['selp'])[0], tgt=.8, nmax=6, axes='two',
                   dc=torch.as_tensor(z['dc'].astype(np.float32), device=AUX))]
    for p in ps:
        if p['rows'].size and p['rows'].max() >= len(sc.E0): return None
        if len(patch_children(sc, p)['par']) != len(p['dc']): return None
    return ps


def distill(sc, tgt_u8, allow, steps, base=None):
    """Write the target onto the named surfaces: the visible-surface rows inside the mask become a new patch (its own
    split, finest within the budget) and only its children's f_dc is solved; earlier patches lose those rows and are
    otherwise frozen; every other row is the HY row byte-identical.  Loss over the WHOLE frame, so splat tails are held
    to the base render wherever the target is unchanged."""
    rows = np.nonzero(allow[sc.qi[sc.E0], sc.ui[sc.E0]])[0]
    if not len(rows): raise RuntimeError('这个区域在三维里没有可见表面')
    drop = np.zeros(len(sc.E0), bool); drop[rows] = True
    patches = [q for q in (drop_rows(sc, p, drop) for p in (base or [])) if q is not None]
    t_px, cnt = pick_split(sc, rows)
    newp = dict(rows=rows, tgt=t_px, nmax=SPLIT_NMAX2, axes='screen', dc=None)
    jc = StateCloud(sc, patches + [newp])
    a, b = jc.ranges[-1]
    tgt = torch.as_tensor(tgt_u8, dtype=torch.float32, device=AUX) / 255.
    P = jc.means[a:b]
    R0 = torch.as_tensor(sc.c0[:3, :3], dtype=torch.float32, device=AUX); t0 = torch.as_tensor(sc.c0[:3, 3], dtype=torch.float32, device=AUX)
    v = torch.matmul(P - t0, R0); z = v[:, 2].clamp_min(1e-6)
    u = (v[:, 0] / z * sc.k0[0, 0] + sc.k0[0, 2]).floor().clamp(0, W0 - 1).long()
    q = (v[:, 1] / z * sc.k0[1, 1] + sc.k0[1, 2]).floor().clamp(0, H0 - 1).long()
    dc = ((tgt[q, u] - .5) / C0).clone().requires_grad_(True)
    Ei = torch.arange(a, b, device=AUX)
    opt = torch.optim.Adam([dc], lr=.02)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.002)
    for it in range(steps):
        img, _ = jc.render(sc.c0, sc.k0, W0, H0, colors=jc.colors_with(Ei, dc))
        loss = (img - tgt).abs().mean() + .2 * (1 - ssim(img.clamp(0, 1), tgt))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        newp['dc'] = dc.detach(); jc.col[a:b, 0, :] = newp['dc']
        img, _ = jc.render(sc.c0, sc.k0, W0, H0)
        ps = float(-10 * torch.log10(((img.clamp(0, 1) - tgt) ** 2).mean()))
    return jc, patches + [newp], rows, img.clamp(0, 1), ps, dict(child_px=t_px, children=int(b - a))


# ================================================================================================================
# models
# ================================================================================================================
class LoraFile:
    """Lightning LoRA (lora_down / lora_up / alpha per layer); delta = alpha/rank * up . down, merged before FP8."""

    def __init__(self, path):
        from safetensors import safe_open
        self.f = safe_open(str(path), 'pt'); self.keys = set(self.f.keys()); self.used = 0
        self.pairs = sum(k.endswith('.lora_down.weight') for k in self.keys)

    def delta(self, name, dev):
        k = name + '.lora_down.weight'
        if k not in self.keys: return None
        dn = self.f.get_tensor(k).to(dev, torch.float32); up = self.f.get_tensor(name + '.lora_up.weight').to(dev, torch.float32)
        a = float(self.f.get_tensor(name + '.alpha')) if name + '.alpha' in self.keys else float(dn.shape[0])
        self.used += 1
        return torch.matmul(up, dn) * (a / dn.shape[0])


class Parked:
    """Single-card mode: the model's master copy lives in ONE page-locked host block (cudaHostRegister, no power-of-2
    rounding); on(dev) copies it to the card, off() points the model back at the host copy and the card copy is freed."""

    def __init__(self, model):
        self.model = model; refs = {}; order = []
        for mod in model.modules():
            for kind, coll in (('p', mod._parameters), ('b', mod._buffers)):
                for k, t in coll.items():
                    if t is None: continue
                    key = (t.data_ptr(), t.dtype, tuple(t.shape), str(t.device))
                    if key not in refs: refs[key] = []; order.append((key, t))
                    refs[key].append((mod, kind, k))
        lay, off = [], 0
        for _, t in order:
            n = t.numel() * t.element_size(); lay.append((off, n)); off += (n + 63) // 64 * 64
        self.flat = torch.empty(max(off, 64), dtype=torch.uint8); self.slots = []
        for (key, t), (o, n) in zip(order, lay):
            v = self.flat[o:o + n].view(t.dtype).view(t.shape) if n else torch.empty(t.shape, dtype=t.dtype)
            v.copy_(t.detach()); self.slots.append((v, refs[key])); self._point(refs[key], v)   # frees the original
        self.bytes = off
        self.reg = int(torch.cuda.cudart().cudaHostRegister(self.flat.data_ptr(), self.flat.numel(), 0)) == 0

    @staticmethod
    def _point(rs, t):
        for mod, kind, k in rs:
            if kind == 'p': mod._parameters[k].data = t
            else: mod._buffers[k] = t

    def on(self, dev):
        for v, rs in self.slots: self._point(rs, v.to(dev, non_blocking=True))
        torch.cuda.synchronize(dev)

    def off(self):
        for v, rs in self.slots: self._point(rs, v)

    def release(self):
        self.off()
        if self.reg: torch.cuda.cudart().cudaHostUnregister(self.flat.data_ptr()); self.reg = False


class FP8Linear(torch.nn.Module):
    """Weight-only float8 e4m3 with a per-output-channel scale, dequantised per call.  Halves the Qwen transformer
    (41 -> 20.5 GB) so the whole service fits on two cards (12-11 user: keep two cards, release two)."""

    def __init__(self, lin, dev, delta=None):
        super().__init__()
        W = lin.weight.data.to(dev, torch.float32)
        if delta is not None: W += delta
        s = W.abs().amax(1, keepdim=True).clamp_min(1e-12) / 448.
        self.register_buffer('w8', (W / s).to(torch.float8_e4m3fn))
        self.register_buffer('s', s.view(-1))
        self.bias = None if lin.bias is None else torch.nn.Parameter(lin.bias.data.to(dev), requires_grad=False)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):           # x . (s * W8)^T = (x . W8^T) * s  -- one temporary instead of two
        y = Fn.linear(x, self.w8.to(x.dtype)) * self.s.to(x.dtype)
        return y if self.bias is None else y + self.bias.to(x.dtype)


@torch.no_grad()
def quantize_(model, dev, keep, lora=None):
    """Every nn.Linear not kept -> FP8Linear on dev (LoRA merged first, in fp32); the rest of the model moves to dev."""
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not keep(n)]
    for n in names:
        pn, _, cn = n.rpartition('.')
        parent = model.get_submodule(pn) if pn else model
        setattr(parent, cn, FP8Linear(getattr(parent, cn), dev, lora.delta(n, dev) if lora else None))
    model.to(dev)
    return len(names)


class Models:
    def __init__(self):
        self.qwen = None; self.te = None; self.pipe = None; self.sam = None; self.cog = None; self.mode = None; self.fp8 = None
        self.parked = None; self.on = None; self.swap_s = 0.
        self.edits = []
        self.small_loaded = False
        self.run8 = Run8Adapter(RUN8_CKPT)

    def load_small(self):
        if self.small_loaded: return
        from transformers import Sam3Model, Sam3Processor
        p = MODELS / 'sam3'
        self.sproc = Sam3Processor.from_pretrained(p, local_files_only=True)
        self.snet = Sam3Model.from_pretrained(p, local_files_only=True, torch_dtype=torch.bfloat16).to(AUX).eval()
        sys.path.insert(0, str(V / 'scorer'))
        from score import Classifier
        self.cog = Classifier(device='cuda:0')
        self.small_loaded = True
        log('small models ready (SAM3, CogAff)')

    def load_big(self):
        if self.pipe is not None: return
        t0 = time.time()
        from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel, FlowMatchEulerDiscreteScheduler
        from transformers import Qwen2_5_VLForConditionalGeneration
        BF = torch.bfloat16
        free = torch.cuda.mem_get_info(AUX)[0] / 2 ** 30
        lora = LoraFile(LORA) if LORA.exists() else None
        if SINGLE:
            if free < 23: raise RuntimeError('卡上空闲显存 %.1f GiB，单卡模式至少要 23 GiB' % free)
            # transformer first (its 38 GiB bf16 host copy is freed layer by layer), FP8 onto the card, then parked
            tr = QwenImageTransformer2DModel.from_pretrained(QWEN, subfolder='transformer', torch_dtype=BF,
                                                             local_files_only=True).eval()
            quantize_(tr, TR, keep=lambda n: not n.startswith('transformer_blocks.'), lora=lora)
            ptr = Parked(tr); gc.collect(); torch.cuda.empty_cache()
            te = Qwen2_5_VLForConditionalGeneration.from_pretrained(QWEN, subfolder='text_encoder', torch_dtype=BF,
                                                                    local_files_only=True).eval()
            pte = Parked(te); gc.collect()
            self.parked = dict(te=pte, tr=ptr); self.on = None
            te_fp8 = False
        else:
            # text encoder / planner on the aux card: bf16 when it has room, else FP8 (vision tower and lm_head bf16)
            te = Qwen2_5_VLForConditionalGeneration.from_pretrained(QWEN, subfolder='text_encoder', torch_dtype=BF,
                                                                    local_files_only=True).eval()
            te_fp8 = free < 25
            if te_fp8: quantize_(te, AUX, keep=lambda n: 'visual' in n or n.endswith('lm_head'))
            else: te.to(AUX)
            # transformer: its own card, FP8 weights with the Lightning LoRA merged in fp32 first
            tr = QwenImageTransformer2DModel.from_pretrained(QWEN, subfolder='transformer', torch_dtype=BF,
                                                             local_files_only=True).eval()
            quantize_(tr, TR, keep=lambda n: not n.startswith('transformer_blocks.'), lora=lora)
        self.te = te
        nl = lora.used if lora else 0
        if lora and nl != lora.pairs: raise RuntimeError(f'LoRA merged {nl}/{lora.pairs} layers')
        gc.collect()
        pipe = QwenImageEditPlusPipeline.from_pretrained(QWEN, transformer=tr, text_encoder=self.te, torch_dtype=BF,
                                                         local_files_only=True)
        pipe.vae.to(TR)
        self.fp8 = dict(transformer=True, text_encoder=te_fp8, aux_free_gb=round(free, 1), single_card=SINGLE,
                        host_pinned_gb=round(sum(p.bytes for p in self.parked.values()) / 2 ** 30, 1) if self.parked else 0,
                        pinned_ok=all(p.reg for p in self.parked.values()) if self.parked else None)
        if nl:
            pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(dict(
                base_image_seq_len=256, base_shift=math.log(3), invert_sigmas=False, max_image_seq_len=8192,
                max_shift=math.log(3), num_train_timesteps=1000, shift=1., shift_terminal=None, stochastic_sampling=False,
                time_shift_type='exponential', use_beta_sigmas=False, use_dynamic_shifting=True,
                use_exponential_sigmas=False, use_karras_sigmas=False))
            self.mode = dict(name='lightning-8', steps=8, cfg=1.)
        else:
            self.mode = dict(name='base-20', steps=20, cfg=4.)
        self.pipe = pipe
        from diffusers import QwenImageEditPlusPipeline as P
        self.edit = P(scheduler=pipe.scheduler, vae=pipe.vae, text_encoder=None, tokenizer=pipe.tokenizer,
                      processor=pipe.processor, transformer=tr)
        self.edit.set_progress_bar_config(disable=True)
        self.edits = [self.edit]
        if TR2 is not None and not SINGLE:
            # second copy of the (already FP8 + Lightning-merged) transformer: through host memory, never two on one card
            import copy
            t1 = time.time()
            tr.to('cpu'); tr2 = copy.deepcopy(tr); tr.to(TR); tr2.to(TR2); gc.collect()
            vae2 = copy.deepcopy(pipe.vae).to(TR2)
            e2 = P(scheduler=copy.deepcopy(pipe.scheduler), vae=vae2, text_encoder=None, tokenizer=pipe.tokenizer,
                   processor=pipe.processor, transformer=tr2)
            e2.set_progress_bar_config(disable=True)
            self.edits.append(e2)
            log('second transformer on %s in %.0fs' % (TR2, time.time() - t1))
        log('Qwen ready (%s, %d LoRA layers merged, fp8 %s) in %.0fs; cards used %s' % (
            self.mode['name'], nl, self.fp8, time.time() - t0,
            ['%.1f GB' % (torch.cuda.memory_allocated(i) / 2 ** 30) for i in range(torch.cuda.device_count())]))

    def use(self, which):
        """Single-card mode: make 'te' (planner/text encoder) or 'tr' (transformer) the model on the card."""
        if self.parked is None or self.on == which: return
        t0 = time.time()
        if self.on: self.parked[self.on].off()
        self.parked[which].on(AUX); self.on = which
        self.swap_s += time.time() - t0

    def park(self):
        """Single card, idle: the model on the card goes back to its pinned host copy -- the card is free for others and
        the next job puts it back in ~1 s (a full reload from disk is ~50 s)."""
        if self.parked is None or self.on is None: return
        self.parked[self.on].off(); self.on = None
        gc.collect(); torch.cuda.empty_cache()
        log('Qwen parked in host RAM after idle (card %.1f GB)' % (torch.cuda.memory_allocated(AUX) / 2 ** 30))

    def unload_big(self):
        if self.pipe is None: return
        self.run8.detach()
        if self.parked:
            for p_ in self.parked.values(): p_.release()
        self.parked = None; self.on = None
        self.pipe = self.edit = self.te = None; self.edits = []
        gc.collect(); torch.cuda.empty_cache()
        log('Qwen released after idle (host copies dropped)')

    DESCRIBE_STRICT = (
        '\nThe earlier answer was too short. Write the "structure" as ONE FULL SENTENCE of at least 8 words that names '
        'the outlined thing, its parts and where it stands in the room (for example "A long white painted wall with a '
        'plain surface, running along the left side of the gallery and meeting the floor, seen at eye level."). '
        'A bare noun is not an answer.')

    @torch.inference_mode()
    def _describe_once(self, im, target, extra=''):
        proc = self.pipe.processor
        msgs = [{'role': 'user', 'content': [
            {'type': 'image'},
            {'type': 'text', 'text': (DESCRIBE_TMPL % (target, '/'.join(RUN8_KINDS))) + extra},
        ]}]
        txt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inp = proc(text=[txt], images=[im], return_tensors='pt').to(AUX)
        out = self.te.generate(**inp, max_new_tokens=320, do_sample=False,
                               eos_token_id=[151645, 151643], pad_token_id=151643)
        raw = proc.tokenizer.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r'\{.*\}', raw, re.S)
        try:
            ann = json.loads(m.group(0)) if m else {}
        except Exception:
            ann = {}
        return ann, raw.strip()

    @torch.inference_mode()
    def run8_describe(self, img_pil, target):
        """Describe ONLY the red-outlined named object using base Qwen2.5-VL (run8 LoRA off).  A one-word "structure"
        gives run8 almost nothing to condition on (12-12: it answered "wall", and the surface plans stopped varying with
        the feeling), so an answer under 4 words is re-asked once and the longer one is kept."""
        self.use('te')
        im = resize_run8_image(img_pil)
        ann, raw = self._describe_once(im, target)
        struct = str(ann.get('structure', '')).strip()
        retried = False
        if len(struct.split()) < 8:
            ann2, raw2 = self._describe_once(im, target, self.DESCRIBE_STRICT)
            s2 = str(ann2.get('structure', '')).strip()
            if len(s2.split()) > len(struct.split()):
                ann, raw, struct, retried = ann2, raw2, s2, True
        struct = struct or f'{target}, seen at eye level'
        kind = str(ann.get('surface_kind', '')).strip().lower()
        kind = kind if kind in RUN8_KINDS else 'furniture'
        look = str(ann.get('surface_text', '')).strip()
        return dict(structure=struct, surface_kind=kind, surface_text=look, raw=raw[:600], retried=retried)

    @torch.inference_mode()
    def run8_sample(self, img_pil, structure, surfaces, elements, emotions,
                    n_seeds=6, seed0=41000, temperature=1.0, with_table=True, on_step=None):
        """Run our trained run8 editing-plan model (LoRA + 8D emotion embedding) on one object/scene record."""
        if not self.run8.available():
            raise RuntimeError(f'未找到 run8 权重目录：{RUN8_CKPT}')
        self.use('te')
        proc = self.pipe.processor
        self.run8.attach(self.te, proc.tokenizer)
        w_list, emo_weights = normalize_emo_weights(emotions)
        w_vec = torch.tensor([w_list], dtype=torch.float32)
        user_txt = build_user_text(structure, surfaces, elements, with_table=with_table)
        msgs = [{'role': 'system', 'content': RUN8_SYSTEM},
                {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': user_txt}]}]
        chat = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        im = resize_run8_image(img_pil)
        inp = proc(text=[chat], images=[im], return_tensors='pt').to(AUX)
        samples = []
        n_seeds = max(1, min(int(n_seeds), 16))
        temp = float(temperature)
        with self.run8.using(AUX, w_vec):
            for s in range(n_seeds):
                sd = int(seed0) + 10 * s
                torch.manual_seed(sd)
                if AUX.type == 'cuda':
                    torch.cuda.manual_seed_all(sd)
                gen_kw = dict(max_new_tokens=560, eos_token_id=[151645, 151643], pad_token_id=151643)
                if temp <= 0.01:
                    gen_kw['do_sample'] = False
                else:
                    gen_kw.update(do_sample=True, temperature=temp, top_k=0, top_p=1.0, repetition_penalty=1.0)
                t0 = time.time()
                out = self.te.generate(**inp, **gen_kw)
                raw = proc.tokenizer.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
                aspects, fail, lines = parse_run8_plan(raw)
                samples.append(dict(seed=sd, raw=raw, aspects=aspects, lines=lines,
                                    fail_lines=fail, secs=round(time.time() - t0, 2)))
                if on_step:
                    on_step(s + 1, n_seeds)
        target_names = [str(x.get('target', '')).strip() for x in (surfaces or []) if x.get('target')]
        summary = summarize_samples(samples, target_names=target_names)
        return dict(prompt_text=user_txt, emo_weights=emo_weights, samples=samples, summary=summary)

    # ---- planner: the Qwen2.5-VL text encoder is the full instruct model, so it also writes the plan --------------
    # LOCAL edits (12-10 user): the request names a thing and a feeling ("\u63d0\u9ad8\u5899\u58c1\u7684\u6e29\u99a8\u611f", "\u589e\u5f3a\u6905\u5b50\u7684\u60b2\u4f24\u611f");
    # only that thing's surface changes -- material, colour, pattern, texture -- never the light, never anything else.
    PLAN = (
        "The picture shows a room of a 3D scene. The user's request: \u00ab{text}\u00bb.\n"
        "The request asks to change how one or a few NAMED THINGS in the room feel (for example 'make the walls cosier', "
        "'make the chair sadder'). This is a LOCAL edit: only the things the user names change; every other thing in the "
        "room, and the lighting, stays exactly as it is.\n"
        "{named}"
        "For every thing the user names:\n"
        "1. find it in the picture and name it with the plain English noun for what is actually visible there, the word an "
        "object segmenter would use (if the user says chair and the picture shows a bench, write bench; "
        "\u5899/\u5899\u58c1/\u5899\u9762 = wall, \u5730\u677f/\u5730\u9762 = floor, \u5929\u82b1\u677f = ceiling);\n"
        "2. take the feeling the user wants for that thing (one of: amusement, awe, contentment, excitement, anger, "
        "disgust, fear, sadness; if the user asks to reduce a feeling, take the label that best opposes it);\n"
        "3. design a new SURFACE look for that thing only: one specific material, two or three named colours, and one bold, "
        "concrete motif or wear pattern (e.g. 'peeling cold blue paint with dark rain-drip streaks', 'gold-veined black "
        "marble with an inlaid sunburst'). For the negative feelings (sadness, fear, anger, disgust) carry the feeling with "
        "colour, wear, damage, stains and decay, not with decorative motifs: crisp ornaments read as stylish, not as a "
        "feeling. Exaggerate: the feeling must be unmistakable at first glance even where the "
        "thing is small in the picture, and it must look clearly different from now. Invent your own design from the "
        "palette below rather than copying it. Never change its shape, size or position; never add objects, decorations, "
        "text or people.\n"
        "If the request names no thing, choose the single surface that best carries the feeling (usually the walls).\n"
        "Surface palette per feeling (adapt it, it is not a script):\n{guide}"
        "Answer with JSON only, exactly in this form:\n"
        '{{"items": [{{"target": "<1-2 English words>", "aliases": ["<another English name for the same thing>"], '
        '"target_zh": "<Chinese name of the thing>", "emotion": "<label>", '
        '"change": "<new material + colour + pattern, 12-30 English words>"}}], '
        '"summary_zh": "<one short Chinese sentence>"}}')

    @torch.inference_mode()
    def plan(self, img_u8, text):
        self.use('te')
        proc = self.pipe.processor
        small = Image.fromarray(img_u8).resize((672, 392), Image.Resampling.BICUBIC)
        guide = ''.join(f'- {e}: {EMO_LOOK[e]}.\n' for e in EMOS)
        ns = self.named(text)
        named = ('The request names: %s.  Your items must be about exactly these things and nothing else: do not pick a '
                 'different thing.  Find each one in the picture and give as "target" the noun for what is actually visible '
                 'there (a "chair" that is a bench in the picture is a bench); put the requested word, and one more synonym, '
                 'in "aliases".\n' % ', '.join(ns)) if ns else ''
        msg = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
               "<|vision_start|><|image_pad|><|vision_end|>" + self.PLAN.format(text=text, guide=guide, named=named) +
               "<|im_end|>\n<|im_start|>assistant\n")
        inp = proc(text=[msg], images=[small], return_tensors='pt').to(AUX)
        eos = proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
        out = self.te.generate(**inp, max_new_tokens=420, do_sample=False, eos_token_id=eos, pad_token_id=eos)
        raw = proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        return raw, parse_plan(raw, text)

    VAGUE = {'none', 'atmosphere', 'environment', 'room', 'space', 'mood', 'vibe', 'place', 'scene', 'overall', 'ambiance',
             'ambience', 'surroundings', 'everything', 'interior'}

    @torch.inference_mode()
    def named(self, text):
        """The thing(s) the request names, as English nouns -- from the request ALONE (text-only, same instruct model).
        The picture-dependent planner can drift off the request (12-11: on a heavily edited stacked picture 'chair' became
        'floor'); handing it the named nouns keeps the plan on what was asked.  A yes/no 'does the plan match' check does
        not work with this model (it answers 'no' to nearly everything, 9/22 right); extraction does."""
        self.use('te')
        q = ("Request (Chinese): \u00ab%s\u00bb\nWhich English noun(s) does the request ask to change? Answer with the nouns "
             "only, comma separated, or 'none' if no single thing is named." % text)
        proc = self.pipe.processor
        msg = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n"
        inp = proc.tokenizer([msg], return_tensors='pt').to(AUX)
        eos = proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
        out = self.te.generate(**inp, max_new_tokens=16, do_sample=False, eos_token_id=eos, pad_token_id=eos)
        raw = proc.tokenizer.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0]
        ns = [w.strip(' .\n').lower() for w in raw.split(',')]
        ns = [w for w in ns if w and w not in self.VAGUE and len(w) < 30]
        log('named %r -> %s' % (text, ns))
        return ns

    @torch.inference_mode()
    def encode(self, pil, prompt):
        """Prompt + condition-image embeddings (text encoder).  Split from denoise so that, on one card, every crop is
        encoded before the single swap to the transformer."""
        from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions
        self.use('te')
        cw, ch = calculate_dimensions(CONDITION_IMAGE_SIZE, pil.width / pil.height)
        cimg = self.pipe.image_processor.resize(pil, ch, cw)
        pe, pm = self.pipe.encode_prompt(image=[cimg], prompt=[prompt], device=AUX)
        kw = dict(prompt_embeds=pe.to(TR), prompt_embeds_mask=pm.to(TR))
        if self.mode['cfg'] > 1:
            ne, nm = self.pipe.encode_prompt(image=[cimg], prompt=[' '], device=AUX)
            kw.update(negative_prompt_embeds=ne.to(TR), negative_prompt_embeds_mask=nm.to(TR))
        return kw

    @torch.inference_mode()
    def denoise(self, pil, kw, seed, slot=0):
        self.use('tr')
        ed = self.edits[slot]
        if slot:                                    # the prompt embeddings were made for the first transformer's card
            dev = ed.transformer.device
            kw = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in kw.items()}
        im = ed(image=[pil], true_cfg_scale=self.mode['cfg'], num_inference_steps=self.mode['steps'], height=GEN_H,
                       width=GEN_W, generator=torch.Generator('cpu').manual_seed(int(seed)), **kw).images[0]
        return im.resize(pil.size, Image.Resampling.LANCZOS)

    @torch.inference_mode()
    def segment(self, sc, prompts):
        """SAM3 text masks on the untouched anchor render (vision features cached per scene)."""
        if sc.seg_cache is None:
            pil = Image.fromarray(u8(sc.before))
            pix = self.sproc(images=pil, return_tensors='pt').pixel_values.to(AUX, torch.bfloat16)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                sc.seg_cache = (pil, self.snet.get_vision_features(pixel_values=pix))
        pil, vis = sc.seg_cache
        out = {}
        for p in prompts:
            args = self.sproc(images=pil, text=p, return_tensors='pt').to(AUX); del args['pixel_values']
            with torch.autocast('cuda', dtype=torch.bfloat16):
                res = self.sproc.post_process_instance_segmentation(self.snet(vision_embeds=vis, **args), threshold=.3,
                                                                    mask_threshold=.5, target_sizes=[(H0, W0)])[0]
            out[p] = res['masks'].any(0).cpu().numpy() if len(res['scores']) else np.zeros((H0, W0), bool)
        return out

    @torch.inference_mode()
    def emotions(self, imgs_u8):
        from cogaff_v1320_directional.erp_adapter import differentiable_dino_preprocess
        a = self.cog.adapter
        x = torch.from_numpy(np.stack([np.asarray(Image.fromarray(i).resize((256, 256), Image.Resampling.BICUBIC))
                                       for i in imgs_u8])).to(AUX).permute(0, 3, 1, 2).float() / 255
        x = differentiable_dino_preprocess(x, resize_shortest_edge=a.dino_resize_shortest_edge,
                                           crop_size=a.dino_crop_size).to(a._backbone_dtype())
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = a.backbone(pixel_values=x)
        pooled = pred.pooler_output if pred.pooler_output is not None else pred.last_hidden_state[:, 0]
        lg = a.evaluator(Fn.normalize(pooled.float(), dim=-1), domain_adversary_scale=0.)['label_logits']
        pr = (lg / a.calibration_temperature + a.calibration_bias).sigmoid().cpu().numpy()
        return [{l: round(float(p), 4) for l, p in zip(self.cog.labels, row)} for row in pr]


EMO_LOOK = dict(
    amusement='candy pastels, polka dots, rainbow stripes, playful cartoon doodles, glossy toy-like finish',
    awe='white or black marble with gold veining, gilded fluted or ornamental relief, a large inlaid starburst, '
        'deep midnight blue with gold stars',
    contentment='warm honey oak, cream and soft terracotta, linen weave, small botanical or quilted patterns, soft velvet',
    excitement='saturated neon magenta, orange and electric blue, bold zigzag, stripe, lightning-bolt or confetti patterns, '
               'glossy lacquer',
    anger='harsh red and black, jagged shard patterns, scorched, dented and rough metal, cracks',
    disgust='grimy yellow-brown stains, slimy green film, rotten wet surfaces, mouldy spots',
    fear='peeling stained wallpaper with black mould and water streaks, cracked dirty concrete, rust, scratch marks, '
         'cold sickly green-grey',
    sadness='faded cold grey-blue, peeling paint with dark rain-drip streaks, cracked weathered grey wood, '
            'water stains, worn and bleached, desaturated')
EMO_MOOD = dict(amusement='playful, cheerful and fun', awe='majestic, grand and awe-inspiring',
                contentment='warm, cosy and comforting', excitement='thrilling, energetic and exciting',
                anger='harsh, aggressive and infuriating', disgust='grimy, repulsive and disgusting',
                fear='eerie, menacing and frightening', sadness='melancholy, gloomy and sad')
# generic Chinese words -> labels / nouns; only a fallback when the planner's JSON is unusable (no scene constants)
ZH_EMO = [('温馨', 'contentment'), ('温暖', 'contentment'), ('安心', 'contentment'), ('舒适', 'contentment'),
          ('满足', 'contentment'), ('治愈', 'contentment'), ('敬畏', 'awe'), ('庄严', 'awe'), ('宏伟', 'awe'),
          ('震撼', 'awe'), ('神圣', 'awe'), ('兴奋', 'excitement'), ('热烈', 'excitement'), ('激动', 'excitement'),
          ('活力', 'excitement'), ('愉悦', 'amusement'), ('俏皮', 'amusement'), ('有趣', 'amusement'),
          ('开心', 'amusement'), ('快乐', 'amusement'), ('童趣', 'amusement'), ('好玩', 'amusement'),
          ('恐惧', 'fear'), ('恐怖', 'fear'), ('害怕', 'fear'), ('阴森', 'fear'), ('诡异', 'fear'), ('不安', 'fear'),
          ('悲伤', 'sadness'), ('难过', 'sadness'), ('忧郁', 'sadness'), ('孤独', 'sadness'), ('伤感', 'sadness'),
          ('压抑', 'sadness'), ('失落', 'sadness'), ('愤怒', 'anger'), ('生气', 'anger'), ('火大', 'anger'),
          ('烦躁', 'anger'), ('暴躁', 'anger'), ('厌恶', 'disgust'), ('恶心', 'disgust'), ('肮脏', 'disgust')]
ZH_OBJ = [('天花板', 'ceiling', '天花板'), ('吊顶', 'ceiling', '天花板'), ('墙', 'wall', '墙壁'), ('地板', 'floor', '地板'),
          ('地面', 'floor', '地面'), ('地毯', 'carpet', '地毯'), ('长凳', 'bench', '长凳'), ('凳', 'bench', '凳子'),
          ('椅', 'chair', '椅子'), ('沙发', 'sofa', '沙发'), ('桌', 'table', '桌子'), ('窗帘', 'curtain', '窗帘'),
          ('窗', 'window', '窗户'), ('门', 'door', '门'), ('画框', 'picture frame', '画框'), ('画', 'painting', '画'),
          ('柜', 'cabinet', '柜子'), ('书架', 'bookshelf', '书架'), ('床', 'bed', '床'), ('灯', 'lamp', '灯'),
          ('柱', 'column', '柱子'), ('楼梯', 'stairs', '楼梯')]


def parse_plan(raw, text):
    m = re.search(r'\{.*\}', raw, re.S)
    plan = None
    if m:
        s = m.group(0)
        for cand in (s, re.sub(r',\s*([}\]])', r'\1', s)):
            try:
                plan = json.loads(cand); break
            except Exception:
                pass
    if not isinstance(plan, dict): plan = {}
    kw_emo = [e for w, e in ZH_EMO if w in text] + [e for e in EMOS if e in text.lower()]
    emo0 = kw_emo[0] if kw_emo else 'contentment'
    items = []
    for it in plan.get('items', []) if isinstance(plan.get('items'), list) else []:
        if not isinstance(it, dict) or not it.get('target'): continue
        e = str(it.get('emotion', '')).strip().lower(); e = e if e in EMOS else emo0
        al = it.get('aliases') if isinstance(it.get('aliases'), list) else []
        items.append(dict(target=str(it['target']).strip().lower()[:40],
                          aliases=[str(a).strip().lower()[:40] for a in al if str(a).strip()][:3],
                          target_zh=str(it.get('target_zh', '') or it['target']).strip()[:20], emotion=e,
                          change=str(it.get('change', '') or EMO_LOOK[e]).strip()[:260]))
    items = items[:4]
    if not items:     # planner failed: nouns from the text, else the walls
        seen = set()
        for w, en, zh in ZH_OBJ:
            if w in text and en not in seen: seen.add(en); items.append(dict(target=en, aliases=[], target_zh=zh,
                                                                            emotion=emo0, change=EMO_LOOK[emo0]))
        items = items[:4] or [dict(target='wall', aliases=[], target_zh='墙壁', emotion=emo0, change=EMO_LOOK[emo0])]
    return dict(items=items, emotion=items[0]['emotion'], lighting='',
                summary_zh=str(plan.get('summary_zh', '') or '').strip()[:200], parsed=bool(m))


def edit_prompt(items):
    names = ', '.join(f"the {it['target']}" for it in items)
    looks = '; '.join(f"the {it['target']} must look {EMO_MOOD[it['emotion']]}: {it['change']}" for it in items)
    return ("Edit Picture 1. Change ONLY " + names + ". " + looks + ". Change only the surface of " + names +
            " (material, colour, bold pattern, texture) and keep its exact shape, outline, size and position. Everything "
            "else in the picture -- every other object and surface, the lighting, the shadows, the camera viewpoint and "
            "perspective -- stays exactly the same. Add nothing, remove nothing, no text, no people.")


PLANE_TAU = .03        # "on the plane" tolerance, in units of the scene's median depth
PLANE_REACH = 130      # px: how far from the named mask the plane may extend it


def plane_extend(sc, m):
    """Surface-domain completion for an upward-facing plane (floor, table top): every pixel that lies ON the plane and
    within PLANE_REACH of the mask joins it.  A text segmenter (SAM) answers "what is a floor" and leaves out what glossy
    floors carry baked into their colour -- an object's reflection and shadow (the brown band under the bench) -- but the
    geometry says those pixels ARE the floor (12-11: the band sat 0.008 median-depths from the plane, the bench body 0.18).
    Returns the extra pixels, or None when the mask is not one upward plane."""
    D, A = sc.D, sc.A
    ok = m & (A > .5) & (D > 0)
    if ok.sum() < 500: return None
    P = sc.points(); pts = P[ok].astype(np.float64)
    if len(pts) > 200000: pts = pts[np.random.RandomState(0).choice(len(pts), 200000, replace=False)]
    for _ in range(6):                                              # trimmed least-squares plane
        c = pts.mean(0); w, V = np.linalg.eigh(np.cov((pts - c).T)); n = V[:, 0]
        r = np.abs(np.matmul(pts - c, n)); pts = pts[r <= max(np.percentile(r, 70), 1e-4)]
    c = pts.mean(0); w, V = np.linalg.eigh(np.cov((pts - c).T)); n = V[:, 0]
    up = -sc.c0[:3, 1]
    if np.dot(n, up) < 0: n = -n
    if np.dot(n, up) < .9: return None                              # not an upward plane (wall, object)
    sd = np.abs(np.matmul(P.astype(np.float64) - c, n)) / sc.depth_med
    if (sd[ok] < PLANE_TAU).mean() < .85: return None              # the named thing is not planar
    on = (sd < PLANE_TAU) & (A > .5) & (D > 0)
    reach = ndimage.distance_transform_edt(~m) < PLANE_REACH
    add = ndimage.binary_opening(on & reach & ~m, iterations=2)
    return add if add.sum() else None


def zoom_boxes(U, maxw=.5, pad=.25, min_px=40):
    """Crops for the 2D edit.  Mask components are grouped greedily (largest first) while the group box stays within
    maxw of the frame width; each group gets a box padded by `pad`, at the frame aspect, clamped inside the frame.
    A group that would need >= ~the whole frame makes the edit one full-frame call.  Returns [(box, owned mask)]."""
    lab, n = ndimage.label(U)
    if n == 0: return [((0, H0, 0, W0), U)]
    sl = ndimage.find_objects(lab); size = ndimage.sum(U, lab, range(1, n + 1))
    groups = []                                     # [y0, y1, x0, x1, [labels]]
    for i in np.argsort(-size):
        if size[i] < min_px and groups: groups[0][4].append(i + 1); continue   # specks ride with the biggest
        b = [sl[i][0].start, sl[i][0].stop, sl[i][1].start, sl[i][1].stop]
        for g in groups:
            m = [min(g[0], b[0]), max(g[1], b[1]), min(g[2], b[2]), max(g[3], b[3])]
            if max(m[1] - m[0], (m[3] - m[2]) * H0 / W0) * (1 + 2 * pad) <= maxw * H0:
                g[:4] = m; g[4].append(i + 1); break
        else:
            groups.append(b + [[i + 1]])
    out = []
    for y0, y1, x0, x1, labs in groups:
        h = max(y1 - y0, (x1 - x0) * H0 / W0) * (1 + 2 * pad)
        if h >= .8 * H0: return [((0, H0, 0, W0), U)]
        h = int(max(h, .25 * H0)); w = int(round(h * W0 / H0))
        cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
        by = int(np.clip(cy - h // 2, 0, H0 - h)); bx = int(np.clip(cx - w // 2, 0, W0 - w))
        own = np.isin(lab, labs)
        own = ndimage.binary_dilation(own, iterations=6) & ~ndimage.binary_dilation(np.isin(lab, [l for l in range(1, n + 1) if l not in labs]), iterations=1)
        out.append(((by, by + h, bx, bx + w), own))
    return out


def crop_box(U, pad=.08):
    """Square-ish box around a mask (for the local emotion readout)."""
    ys, xs = np.nonzero(U)
    if not len(ys): return 0, H0, 0, W0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0; s = int(max(h, w) * (1 + 2 * pad))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    hh, ww = min(s, H0), min(s, W0)
    y0 = int(np.clip(cy - hh // 2, 0, H0 - hh)); x0 = int(np.clip(cx - ww // 2, 0, W0 - ww))
    return y0, y0 + hh, x0, x0 + ww


# ================================================================================================================
# jobs
# ================================================================================================================
STAGES = ['加载', '理解', '定位', '二维编辑', '三维写入', '渲染']
JOBS_STATE = {}
RUN8_STATE = {}
LOCK = threading.Lock()
Q = queue.Queue()
M = Models()
SCENE_OBJ = {}
STATUS = dict(state='starting', mode=None, scene=None, queue=0, scenes=['scene'], run8_available=False)


def job_update(jid, **kw):
    with LOCK:
        st = JOBS_STATE[jid]; st.update(kw)
        snap = json.loads(json.dumps(st))
    wjson(JOBS / jid / '作业.json', snap)


def run8_update(rid, **kw):
    with LOCK:
        st = RUN8_STATE[rid]; st.update(kw)
        snap = json.loads(json.dumps(st))
    wjson(RUN8_HIST / f'{rid}.json', snap)


def get_scene(name):
    if name not in SCENE_OBJ:
        for k in list(SCENE_OBJ): del SCENE_OBJ[k]          # one cloud on the card at a time
        gc.collect(); torch.cuda.empty_cache()
        SCENE_OBJ[name] = Scene(name)
    return SCENE_OBJ[name]


EMAP_TAU = 12        # /255: a base pixel this far from the original render counts as edited (bases without a map)


def emo_map_of(sc, base_jid, base_u8):
    """Per-pixel feeling last written on the anchor view: -1 = original scene, k = EMOS[k], -2 = edited, feeling unknown
    (results from before 12-11 14:50 carry no map; their edited pixels are found by difference from the original)."""
    if not base_jid: return np.full((H0, W0), -1, np.int8)
    f = JOBS / base_jid / '情感图.npz'
    if f.exists():
        m = np.load(f)['m']
        if m.shape == (H0, W0): return m.astype(np.int8)
    dd = np.abs(base_u8.astype(np.int16) - u8(sc.before).astype(np.int16)).max(-1)
    m = np.full((H0, W0), -1, np.int8); m[ndimage.binary_dilation(dd > EMAP_TAU, iterations=3)] = -2
    return m


def run_job(jid):
    st = JOBS_STATE[jid]; d = JOBS / jid; T = {}; t_all = time.time()

    def stage(n):
        job_update(jid, stage=n, timing=T)

    stage('加载'); t = time.time()
    M.load_small(); M.load_big(); sc = get_scene(st['scene']); swap0 = M.swap_s
    base = None; frames_before = [f'/files/场景/{sc.name}/前_帧_{i:02d}.jpg' for i in range(NFR)]
    if st.get('base'):                     # stack on an earlier result: its children colours are the starting state
        base = load_state(sc, st['base'])
        if base is None: raise RuntimeError('上一步的结果和当前场景的表面细分不一致，请从原场景开始')
        with torch.no_grad():
            jb = StateCloud(sc, base)
            base_u8 = u8(jb.render(sc.c0, sc.k0, W0, H0)[0]); del jb
        frames_before = JOBS_STATE.get(st['base'], {}).get('frames_after') or frames_before
    else:
        base_u8 = u8(sc.before)
    save_jpg(base_u8, d / '基础.jpg', 92)
    T['加载'] = round(time.time() - t, 1)
    job_update(jid, before=f'/files/场景/{sc.name}/前_锚点.jpg', base_img=f'/files/作业/{jid}/基础.jpg' if base else None,
               frames_before=frames_before, mode=M.mode['name'])

    stage('理解'); t = time.time()
    if st.get('plan'):
        plan, raw = st['plan'], st.get('plan_raw', '')
    else:
        raw, plan = M.plan(base_u8, st['text'])
    T['理解'] = round(time.time() - t, 1)
    job_update(jid, plan=plan, plan_raw=raw)

    stage('定位'); t = time.time()        # SAM3 on the untouched scene: the named thing, by its name or an alias
    found, missing, seg_px, ext_px, masks = [], [], {}, {}, []
    U = np.zeros((H0, W0), bool)
    for it in plan['items']:
        hit = None
        for nm in [it['target']] + it.get('aliases', []):
            m = M.segment(sc, [nm])[nm]
            if m.sum() >= 200: hit = (nm, m); break
        if hit is None: missing.append(it['target_zh'] or it['target']); continue
        it = dict(it, target=hit[0]); found.append(it); seg_px[it['target']] = int(hit[1].sum()); U |= hit[1]
        ext = plane_extend(sc, hit[1])        # a floor also owns its baked-in reflections and shadows
        mi = hit[1] if ext is None else (hit[1] | ext)
        if ext is not None: U |= ext; ext_px[it['target']] = int(ext.sum())
        masks.append((EMOS.index(it['emotion']), ndimage.binary_dilation(mi, iterations=4)))
    if not found: raise RuntimeError('画面里没找到：' + '、'.join(missing))
    U = ndimage.binary_dilation(U, iterations=4)
    # stacking a DIFFERENT feeling on an already-edited surface replaces its look: the 2D editor starts from the original
    # scene there (12-11: "愉快地面" on top of "悲伤地面" kept the black stains because the editor was shown them)
    emap = emo_map_of(sc, st.get('base'), base_u8)
    R = np.zeros((H0, W0), bool)
    for k, mi in masks: R |= mi & (emap != -1) & (emap != k)
    reset_from = sorted({EMOS[int(v)] if v >= 0 else 'unknown' for v in np.unique(emap[R])})
    inp_u8 = base_u8.copy(); inp_u8[R] = u8(sc.before)[R]
    for k, mi in masks: emap[mi] = k
    np.savez_compressed(d / '情感图.npz', m=emap)
    ov = base_u8.astype(np.float32); ov[~U] *= .28
    ov[U & ~ndimage.binary_erosion(U, iterations=3)] = (232, 179, 106)
    save_jpg(ov.astype(np.uint8), d / '区域.jpg', 90)
    # the named thing alone, for an outside planner (run8): its mask and the crop of the picture the editor will see
    cy0, cy1, cx0, cx1 = crop_box(U, pad=.12)
    Image.fromarray((U * 255).astype(np.uint8)).save(d / '对象_掩码.png')
    save_jpg(inp_u8[cy0:cy1, cx0:cx1], d / '对象_裁剪.jpg', 92)
    T['定位'] = round(time.time() - t, 1)
    job_update(jid, region=f'/files/作业/{jid}/区域.jpg', seg_px=seg_px, plane_ext_px=ext_px, missing=missing, found=found,
               area=round(float(U.mean()), 4), reset_px=int(R.sum()), reset_from=reset_from,
               obj_crop=f'/files/作业/{jid}/对象_裁剪.jpg', obj_box=[int(cy0), int(cy1), int(cx0), int(cx1)])

    # ---- run8 (our editing-plan model) writes the surface change instead of the hand-written palette ------------
    # 12-12 user: same page, same one-line text input; only the planner differs.  run8 sees the named thing alone
    # (darkened + outlined anchor render), its one-sentence structure and current look; its samples rarely agree (each
    # candidate one vote) and word overlap picked the WORST one (contentment .946 -> .303), so the top RUN8_K candidates
    # are all edited in 2D with the same seed and the one CogAff reads strongest on the thing's crop is kept.
    variants, r8info = [found], None
    if st.get('change_ov'):        # an outside caller fixed the surface change; target and mask stay the planner's
        variants = [[dict(it, change=st['change_ov'][:260]) for it in found]]
    elif st.get('planner') == 'run8':
        stage('run8 规划'); t = time.time()
        r8info = []
        for i, (it, (_, mi)) in enumerate(zip(found, masks)):
            focus, _ = make_focus_image(inp_u8, mi, pad=.06)
            focus.save(d / f'run8_看到的_{i}.jpg', quality=92)
            desc = M.run8_describe(focus, it['target'])
            name = it['target'] if it['target'].startswith('the ') else 'the ' + it['target']
            cur_look = f"{name}: {desc['surface_text']}" if desc['surface_text'] else name
            out = M.run8_sample(focus, desc['structure'], [dict(target=name, kind=desc['surface_kind'])],
                                [dict(aspect='surface', text=cur_look)], it['emotion'], n_seeds=RUN8_SEEDS,
                                seed0=41000 + 1000 * int(st['seed']))
            sm = out['summary']
            cands = [c['text'] for c in sm['candidates']][:RUN8_K]
            r8info.append(dict(target=it['target'], emotion=it['emotion'], structure=desc['structure'], current=cur_look,
                               focus=f'/files/作业/{jid}/run8_看到的_{i}.jpg', seeds=sm['total_seeds'],
                               keep=sm['keep_seeds'], candidates=[dict(text=c) for c in cands]))
        nk = max(len(r['candidates']) for r in r8info)
        if nk:
            variants = [[dict(it, change=r['candidates'][min(k, len(r['candidates']) - 1)]['text'][:260])
                         if r['candidates'] else it for it, r in zip(found, r8info)] for k in range(nk)]
        T['run8 规划'] = round(time.time() - t, 1)
        job_update(jid, run8=r8info, run8_fallback=not nk, timing=T)

    stage('二维编辑'); t = time.time()
    from qwen91942 import register
    # small things get a zoomed crop (more Qwen pixels on the thing); every crop writes only the mask parts it owns.
    # every variant's crops are encoded before any denoise (one card: a single swap to the transformer)
    boxes = zoom_boxes(U)
    prompts = [edit_prompt(f) for f in variants]
    encs = [[M.encode(Image.fromarray(inp_u8[y0:y1, x0:x1]), p) for (y0, y1, x0, x1), _ in boxes] for p in prompts]
    Wm = np.clip(ndimage.gaussian_filter(U.astype(np.float32), 1.5) * 1.6, 0, 1)[..., None]
    # every (variant, crop) denoise is independent: run them on as many transformer copies as there are (GPU1 + GPU0)
    tasks = [(k, b) for k in range(len(encs)) for b in range(len(boxes))]
    slots = queue.Queue()
    for i_ in range(len(M.edits)): slots.put(i_)

    def _one(kb):
        k_, b_ = kb; (y0_, y1_, x0_, x1_), _ = boxes[b_]
        sl = slots.get()
        try:
            return M.denoise(Image.fromarray(inp_u8[y0_:y1_, x0_:x1_]), encs[k_][b_], st['seed'], slot=sl)
        finally:
            slots.put(sl)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, len(M.edits))) as ex:
        outs = dict(zip(tasks, ex.map(_one, tasks)))
    results = []
    for k, enc in enumerate(encs):
        ed_r = inp_u8.copy(); regs = []
        for b, (((y0, y1, x0, x1), own), kw) in enumerate(zip(boxes, enc)):
            crop = inp_u8[y0:y1, x0:x1]
            e = np.asarray(outs[(k, b)].convert('RGB'), np.uint8)
            r, e = register(e, crop, own[y0:y1, x0:x1].astype(np.float32))
            regs.append(dict(box=[int(y0), int(y1), int(x0), int(x1)], decision=r.get('decision')))
            o = own[y0:y1, x0:x1]
            ed_r[y0:y1, x0:x1][o] = e[o]
        tg = np.clip(np.rint(Wm * ed_r.astype(np.float32) + (1 - Wm) * inp_u8.astype(np.float32)), 0, 255).astype(np.uint8)
        results.append((ed_r, tg, regs))
    best = 0
    if len(results) > 1:
        cy0, cy1, cx0, cx1 = crop_box(masks[0][1])
        e0 = found[0]['emotion']
        reads = M.emotions([tg[cy0:cy1, cx0:cx1] for _, tg, _ in results])
        scores = [float(rd[e0]) for rd in reads]
        best = int(np.argmax(scores))
        for k, (_, tg, _) in enumerate(results):
            save_jpg(tg, d / f'目标_候选{k}.jpg', 88)
        for r in r8info or []:
            for k, c in enumerate(r['candidates']):
                if k < len(scores):
                    c.update(score=round(scores[k], 4), img=f'/files/作业/{jid}/目标_候选{k}.jpg', chosen=k == best)
        job_update(jid, run8=r8info)
    found = variants[best]; prompt = prompts[best]; ed_r, tgt, regs = results[best]
    if len(variants) > 1 or st.get('change_ov'): job_update(jid, found=found)
    reg = dict(decision='/'.join(r_['decision'] or '?' for r_ in regs))
    save_jpg(ed_r, d / '二维.jpg', 92)
    save_jpg(tgt, d / '目标.jpg', 92)
    T['二维编辑'] = round(time.time() - t, 1)
    job_update(jid, raw2d=f'/files/作业/{jid}/二维.jpg', target=f'/files/作业/{jid}/目标.jpg', prompt=prompt,
               registration=reg.get('decision'), zoom=regs)

    stage('三维写入'); t = time.time()
    jc, patches, rows_new, img, ps, sp = distill(sc, tgt, U, st['steps3d'], base)
    save_state(d / '颜色.npz', patches, st.get('base'))
    T['三维写入'] = round(time.time() - t, 1)
    after_u8 = u8(img)
    save_jpg(after_u8, d / '三维_锚点.jpg', 92)
    job_update(jid, after=f'/files/作业/{jid}/三维_锚点.jpg', rows=int(len(rows_new)),
               surface_rows=int(sum(len(q['rows']) for q in patches)), psnr_target=round(ps, 2),
               child_px=sp['child_px'], children=sp['children'])

    stage('渲染'); t = time.time()
    with torch.no_grad():
        for i, cc in enumerate(sc.path):
            save_jpg(u8(jc.render(cc, sc.kf, FW, FH)[0]), d / f'后_帧_{i:02d}.jpg', 85)
    # locality: the largest change against the base, farther than 12 px from the named thing
    dd = np.abs(after_u8.astype(np.int16) - base_u8.astype(np.int16)).max(-1)
    out = ~ndimage.binary_dilation(U, iterations=12)
    far_max = float(dd[out].max()) / 255. if out.any() else None
    y0, y1, x0, x1 = regs[0]['box'] if len(regs) and regs[0]['box'] != [0, H0, 0, W0] else crop_box(U)
    em = M.emotions([base_u8, after_u8, base_u8[y0:y1, x0:x1], tgt[y0:y1, x0:x1], after_u8[y0:y1, x0:x1]])
    T['渲染'] = round(time.time() - t, 1)
    T['总计'] = round(time.time() - t_all, 1)
    T['换卡'] = round(M.swap_s - swap0, 1)
    job_update(jid, frames_after=[f'/files/作业/{jid}/后_帧_{i:02d}.jpg' for i in range(NFR)],
               emotions=dict(before=em[0], after=em[1], local_before=em[2], local_target=em[3], local_after=em[4]),
               crop=[int(y0), int(y1), int(x0), int(x1)], far_max=far_max, stage='完成', status='done', timing=T)
    e0 = found[0]['emotion']
    log('job %s done %.1fs  %s  targets %s  rows %d  children %d @ %.2f px  psnr %.2f  far %.4f  local %s %.3f->%.3f  reset %d px %s' % (
        jid, T['总计'], st['text'], [f"{i['target']}:{i['emotion']}" for i in found], len(rows_new), sp['children'],
        sp['child_px'], ps, far_max or 0, e0, em[2][e0], em[4][e0], int(R.sum()), reset_from))


def _save_b64_image(b64_str, dst_path):
    s = (b64_str or '').strip()
    if ',' in s:
        s = s.split(',', 1)[1]
    raw = base64.b64decode(s)
    im = Image.open(io.BytesIO(raw)).convert('RGB')
    im.save(dst_path, quality=92)
    return im


def _resolve_target_candidates(target_str):
    t = (target_str or '').strip()
    cands = []
    if not t:
        return ['wall']
    if all(ord(c) < 128 for c in t):
        cands.append(t.lower())
    for w, en, _ in ZH_OBJ:
        if w in t and en not in cands:
            cands.append(en)
    if not cands:
        try:
            cands.extend(M.named(t))
        except Exception:
            pass
    # Common gallery/indoor aliases so "chair" finds "bench" automatically
    extra = []
    for c in cands:
        if c == 'chair': extra.append('bench')
        elif c == 'ground': extra.append('floor')
        elif c == 'floor': extra.append('ground')
        elif c == 'bench': extra.append('chair')
    for e in extra:
        if e not in cands: cands.append(e)
    return cands or [t.lower()]


def run_run8_extract(rid):
    st = RUN8_STATE[rid]; d = RUN8_DIR / rid; d.mkdir(parents=True, exist_ok=True); t_all = time.time()
    run8_update(rid, stage='加载模型')
    M.load_small(); M.load_big()
    target_in = (st.get('target') or '').strip() or 'wall'
    img_path = d / '输入图.jpg'
    mask_frac = None; hit_name = target_in; ext_px = 0; seg_px = 0
    if st.get('uploaded_path') and Path(st['uploaded_path']).exists():
        focus_pil = Image.open(st['uploaded_path']).convert('RGB')
        focus_pil.save(d / '焦点图.jpg', quality=92)
        focus_url = f'/files/run8/{rid}/焦点图.jpg'
        base_url = f'/files/run8/{rid}/上传原图.jpg'
        cands = _resolve_target_candidates(target_in)
        hit_name = cands[0]
    else:
        run8_update(rid, stage='定位物体')
        sc = get_scene(st.get('scene') or 'scene')
        if st.get('base'):
            base_patches = load_state(sc, st['base'])
            if base_patches is None:
                raise RuntimeError('基础作业与当前场景不一致')
            with torch.no_grad():
                jb = StateCloud(sc, base_patches)
                base_u8 = u8(jb.render(sc.c0, sc.k0, W0, H0)[0]); del jb
        else:
            base_u8 = u8(sc.before)
        save_jpg(base_u8, img_path, 92)
        base_url = f'/files/run8/{rid}/输入图.jpg'
        cands = _resolve_target_candidates(target_in)
        hit = None
        for nm in cands:
            m = M.segment(sc, [nm])[nm]
            if m.sum() >= 200:
                hit = (nm, m); break
        if hit is None:
            raise RuntimeError('画面里没找到：' + target_in)
        hit_name, m = hit; seg_px = int(m.sum())
        ext = plane_extend(sc, m)
        if ext is not None:
            m = m | ext; ext_px = int(ext.sum())
        U = ndimage.binary_dilation(m, iterations=4)
        Image.fromarray((U * 255).astype(np.uint8)).save(d / '掩码.png')
        focus_pil, mask_frac = make_focus_image(base_u8, U, pad=0.06)
        focus_pil.save(d / '焦点图.jpg', quality=92)
        focus_url = f'/files/run8/{rid}/焦点图.jpg'

    run8_update(rid, stage='提取结构', focus_img=focus_url, base_img=base_url, target_en=hit_name,
                seg_px=seg_px, plane_ext_px=ext_px, mask_frac=round(mask_frac, 4) if mask_frac is not None else None)
    desc = M.run8_describe(focus_pil, hit_name)
    surf_name = hit_name if hit_name.startswith('the ') else f'the {hit_name}'
    el_text = f"{surf_name}: {desc['surface_text']}" if desc['surface_text'] else surf_name
    surfaces = [dict(target=surf_name, kind=desc['surface_kind'])]
    elements = [dict(aspect='surface', text=el_text)]
    prompt_preview = build_user_text(desc['structure'], surfaces, elements, with_table=True)
    run8_update(rid, status='done', stage='完成',
                structure=desc['structure'], surfaces=surfaces, elements=elements,
                surface_kind=desc['surface_kind'], surface_text=desc['surface_text'],
                describe_raw=desc['raw'], prompt_text=prompt_preview,
                secs=round(time.time() - t_all, 1))
    log('run8 extract %s done %.1fs  target %s -> %s (%s)' % (rid, time.time() - t_all, target_in, hit_name, desc['surface_kind']))


def _load_run8_pil(st, d):
    if st.get('uploaded_path') and Path(st['uploaded_path']).exists():
        return Image.open(st['uploaded_path']).convert('RGB'), f'/files/run8/{st["id"]}/上传原图.jpg'
    url = (st.get('focus_img') or '').strip()
    if url.startswith('/files/'):
        p = (RUN / url[len('/files/'):]).resolve()
        if str(p).startswith(str(RUN.resolve())) and p.exists():
            return Image.open(p).convert('RGB'), url
    sc = get_scene(st.get('scene') or 'scene')
    p = d / '输入图.jpg'
    save_jpg(u8(sc.before), p, 92)
    return Image.open(p).convert('RGB'), f'/files/run8/{st["id"]}/输入图.jpg'


def run_run8_plan(rid):
    st = RUN8_STATE[rid]; d = RUN8_DIR / rid; d.mkdir(parents=True, exist_ok=True); t_all = time.time()
    run8_update(rid, stage='加载模型')
    M.load_small(); M.load_big()
    pil, img_url = _load_run8_pil(st, d)
    n_seeds = max(1, min(int(st.get('n_seeds', 6)), 16))
    run8_update(rid, stage=f'采样 0/{n_seeds}', focus_img=img_url, progress_done=0, progress_total=n_seeds)

    def _step(done, tot):
        run8_update(rid, stage=f'采样 {done}/{tot}', progress_done=done, progress_total=tot)

    out = M.run8_sample(
        pil,
        structure=st.get('structure', ''),
        surfaces=st.get('surfaces') or [],
        elements=st.get('elements') or [],
        emotions=st.get('emotions') or 'contentment',
        n_seeds=n_seeds,
        seed0=int(st.get('seed0', 41000)),
        temperature=float(st.get('temperature', 1.0)),
        with_table=bool(st.get('with_table', True)),
        on_step=_step,
    )
    run8_update(rid, status='done', stage='完成',
                prompt_text=out['prompt_text'], emo_weights=out['emo_weights'],
                samples=out['samples'], summary=out['summary'],
                secs=round(time.time() - t_all, 1))
    log('run8 plan %s done %.1fs  emo %s  active %d/%d  rec %r' % (
        rid, time.time() - t_all, out['emo_weights'],
        out['summary']['active_seeds'], out['summary']['total_seeds'], out['summary']['recommended']))


def worker():
    last = time.time()
    try:
        STATUS['run8_available'] = M.run8.available()
        ok = []
        for n, c in SCENES.items():
            try:
                fitted_data(Path(c['world']) / 'gs_result', c['step']); ok.append(n)
            except Exception:
                pass
        STATUS['scenes'] = ok or ['scene']
        if NO_GPU:
            STATUS.update(state='no_gpu', mode='no-gpu', scene=os.environ.get('V91982_SCENE0', 'scene'))
            log('started in V91982_NO_GPU=1 mode (UI/history only, no GPU memory used)')
        else:
            STATUS['state'] = 'loading'
            M.load_small(); M.load_big(); get_scene(os.environ.get('V91982_SCENE0', 'scene'))
            STATUS.update(state='ready', mode=M.mode['name'], scene=os.environ.get('V91982_SCENE0', 'scene'))
        last = time.time()                # idle counts from when the models are ready, not from process start
    except Exception:
        log('startup failed\n' + traceback.format_exc()); STATUS['state'] = 'error'
    while True:
        try:
            item = Q.get(timeout=30)
        except queue.Empty:
            if NO_GPU:
                continue
            idle = time.time() - last
            if M.pipe is not None and M.parked and idle > IDLE_MIN * 60 and STATUS.get('state') == 'ready':
                M.park(); STATUS['state'] = 'parked'   # (after startup nothing is on the card yet: park() is a no-op)
            if M.pipe is not None and idle > (DROP_MIN if M.parked else IDLE_MIN) * 60:
                M.unload_big(); STATUS['state'] = 'idle (models released)'
            continue
        if item == WARM:                   # the page was opened while the models were released: load them now
            if NO_GPU:
                continue
            try:
                if M.pipe is None:
                    STATUS['state'] = 'loading'; M.load_small(); M.load_big()
                    STATUS.update(state='ready', mode=M.mode['name'])
            except Exception:
                log('warm-up failed\n' + traceback.format_exc()); STATUS['state'] = 'idle (models released)'
            finally:
                last = time.time()
            continue
        STATUS['queue'] = Q.qsize()
        if isinstance(item, tuple):
            kind, rid = item
            try:
                if NO_GPU:
                    raise RuntimeError('当前处于无卡预览模式，启动 5090 GPU 服务后即可运行实时推理')
                run8_update(rid, status='running', started=time.time(), loading_models=M.pipe is None)
                if M.pipe is None: STATUS['state'] = 'loading'
                if kind == 'run8_extract':
                    run_run8_extract(rid)
                else:
                    run_run8_plan(rid)
                STATUS.update(state='ready', mode=M.mode['name'])
            except Exception:
                tb = traceback.format_exc(); log('run8 %s %s failed\n%s' % (kind, rid, tb))
                run8_update(rid, status='error', error=tb.strip().splitlines()[-1][:300])
            finally:
                last = time.time(); gc.collect()
                if not NO_GPU: torch.cuda.empty_cache()
            continue
        jid = item
        try:
            if NO_GPU:
                raise RuntimeError('当前处于无卡预览模式，启动 5090 GPU 服务后即可执行三维编辑')
            job_update(jid, status='running', started=time.time(), loading_models=M.pipe is None)
            if M.pipe is None: STATUS['state'] = 'loading'
            run_job(jid)
            STATUS.update(state='ready', mode=M.mode['name'], scene=JOBS_STATE[jid]['scene'])
        except Exception:
            tb = traceback.format_exc(); log('job %s failed\n%s' % (jid, tb))
            job_update(jid, status='error', error=tb.strip().splitlines()[-1][:300])
        finally:
            last = time.time(); gc.collect()
            if not NO_GPU: torch.cuda.empty_cache()


# ================================================================================================================
# HTTP
# ================================================================================================================
from fastapi import FastAPI, HTTPException                      # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse        # noqa: E402
from fastapi.staticfiles import StaticFiles                     # noqa: E402
from pydantic import BaseModel                                  # noqa: E402

app = FastAPI()
app.mount('/files', StaticFiles(directory=str(RUN)), name='files')


class EditReq(BaseModel):
    text: str
    scene: str = 'scene'
    seed: int = 0
    reuse: str | None = None      # job id whose plan to reuse (换一版)
    base: str | None = None       # job id to stack on (补充编辑); None = start from the HY scene
    steps3d: int = 300
    change: str | None = None     # override the planner's surface change (run8 A/B); target and mask stay the planner's
    planner: str | None = None    # 'palette' | 'run8'
    run8_id: str | None = None


class Run8ExtractReq(BaseModel):
    scene: str = 'scene'
    base: str | None = None
    target: str = '墙壁'
    image_b64: str | None = None


class Run8PlanReq(BaseModel):
    scene: str = 'scene'
    base: str | None = None
    target: str = 'wall'
    target_zh: str | None = None
    focus_img: str | None = None
    image_b64: str | None = None
    structure: str = ''
    surfaces: list[dict] = []
    elements: list[dict] = []
    emotions: dict[str, float] | str = 'contentment'
    n_seeds: int = 6
    seed0: int = 41000
    temperature: float = 1.0
    with_table: bool = True


@app.get('/')
def index():
    return FileResponse(WEB / 'index.html', headers={'Cache-Control': 'no-store'})


@app.get('/run8')
def run8_page():
    """12-12 user: one page only -- run8 is a planner choice on the main page."""
    return RedirectResponse('/')


WARM = '__warm__'


@app.post('/api/warm')
def warm():
    """Opening the page loads released models in the background, so they are ready by the time the text is typed."""
    if NO_GPU:
        return dict(started=False)
    if M.pipe is None and STATUS.get('state') != 'loading' and WARM not in list(Q.queue):
        STATUS['state'] = 'loading'; Q.put(WARM); return dict(started=True)
    return dict(started=False)


@app.get('/api/status')
def status():
    with LOCK:
        running = [j for j, s in JOBS_STATE.items() if s.get('status') in ('queued', 'running')]
        running_r8 = [r for r, s in RUN8_STATE.items() if s.get('status') in ('queued', 'running')]
    return dict(**STATUS, running=running, running_run8=running_r8, idle_min=IDLE_MIN, no_gpu=NO_GPU)


@app.get('/api/run8/meta')
def run8_meta():
    scenes_info = []
    for n in STATUS.get('scenes', ['scene']):
        anc = SCN / n / '前_锚点.jpg'
        scenes_info.append(dict(name=n, anchor=f'/files/场景/{n}/前_锚点.jpg' if anc.exists() else None))
    return dict(
        emotions=RUN8_EMO,
        emotions_zh={e: EMO_ZH[e] for e in RUN8_EMO},
        aspects=RUN8_ASP,
        kinds=RUN8_KINDS,
        available=M.run8.available(),
        no_gpu=NO_GPU,
        scenes=scenes_info,
    )


@app.post('/api/run8/extract')
def run8_extract(req: Run8ExtractReq):
    if not req.image_b64 and req.scene not in SCENES:
        raise HTTPException(400, 'unknown scene')
    rid = 'r8x_' + time.strftime('%m%d_%H%M%S_') + uuid.uuid4().hex[:4]
    d = RUN8_DIR / rid; d.mkdir(parents=True, exist_ok=True)
    uploaded_path = None
    if req.image_b64:
        up = d / '上传原图.jpg'
        _save_b64_image(req.image_b64, up)
        uploaded_path = str(up)
    st = dict(id=rid, kind='extract', status='queued', stage='排队', created=time.time(),
              scene=req.scene, base=req.base, target=(req.target or '').strip()[:80] or 'wall',
              uploaded_path=uploaded_path)
    with LOCK:
        RUN8_STATE[rid] = st
    wjson(RUN8_HIST / f'{rid}.json', st)
    Q.put(('run8_extract', rid))
    return dict(id=rid)


@app.post('/api/run8/plan')
def run8_plan(req: Run8PlanReq):
    rid = 'r8p_' + time.strftime('%m%d_%H%M%S_') + uuid.uuid4().hex[:4]
    d = RUN8_DIR / rid; d.mkdir(parents=True, exist_ok=True)
    uploaded_path = None
    if req.image_b64:
        up = d / '上传原图.jpg'
        _save_b64_image(req.image_b64, up)
        uploaded_path = str(up)
    st = dict(id=rid, kind='plan', status='queued', stage='排队', created=time.time(),
              scene=req.scene, base=req.base, target=(req.target or '').strip()[:80],
              target_zh=(req.target_zh or '').strip()[:40],
              focus_img=req.focus_img, uploaded_path=uploaded_path,
              structure=(req.structure or '').strip()[:600],
              surfaces=(req.surfaces or [])[:12], elements=(req.elements or [])[:20],
              emotions=req.emotions, n_seeds=max(1, min(int(req.n_seeds), 16)),
              seed0=int(req.seed0), temperature=float(req.temperature),
              with_table=bool(req.with_table))
    with LOCK:
        RUN8_STATE[rid] = st
    wjson(RUN8_HIST / f'{rid}.json', st)
    Q.put(('run8_plan', rid))
    return dict(id=rid)


@app.get('/api/run8/task/{rid}')
def run8_task(rid: str):
    with LOCK:
        if rid not in RUN8_STATE: raise HTTPException(404)
        return JSONResponse(json.loads(json.dumps(RUN8_STATE[rid])))


@app.get('/api/run8/history')
def run8_history():
    with LOCK:
        rows = sorted(RUN8_STATE.values(), key=lambda s: -s.get('created', 0))[:40]
        return JSONResponse(json.loads(json.dumps(rows)))


@app.get('/api/run8/presets')
def run8_presets():
    pf = RUN8_DIR / 'presets.json'
    if pf.exists():
        try:
            return JSONResponse(json.loads(pf.read_text()))
        except Exception:
            pass
    return JSONResponse([])


@app.post('/api/edit')
def edit(req: EditReq):
    if not req.text.strip(): raise HTTPException(400, 'empty text')
    if req.scene not in SCENES: raise HTTPException(400, 'unknown scene')
    jid = time.strftime('%m%d_%H%M%S_') + uuid.uuid4().hex[:4]
    (JOBS / jid).mkdir(parents=True, exist_ok=True)
    st = dict(id=jid, text=req.text.strip()[:400], scene=req.scene, seed=int(req.seed), steps3d=int(req.steps3d),
              status='queued', stage='排队', created=time.time(), base=None,
              change_ov=(req.change or '').strip() or None,
              planner=(req.planner or ('run8' if req.change else 'palette')),
              run8_id=req.run8_id)
    with LOCK:
        if req.reuse and req.reuse in JOBS_STATE and JOBS_STATE[req.reuse].get('plan'):
            r = JOBS_STATE[req.reuse]
            st.update(plan=r['plan'], plan_raw=r.get('plan_raw', ''), text=r['text'], base=r.get('base'))
            st['planner'] = req.planner or r.get('planner') or 'palette'
        elif req.base:
            b = JOBS_STATE.get(req.base)
            if not b or b.get('status') != 'done' or b.get('scene') != req.scene:
                raise HTTPException(400, 'base job not usable')
            st['base'] = req.base
        b = JOBS_STATE.get(st['base']) if st['base'] else None
        st['chain'] = ((b.get('chain') or [b['text']]) if b else []) + [st['text']]
        JOBS_STATE[jid] = st
    wjson(JOBS / jid / '作业.json', st)
    Q.put(jid)
    return dict(id=jid)


@app.get('/api/job/{jid}')
def job(jid: str):
    with LOCK:
        if jid not in JOBS_STATE: raise HTTPException(404)
        return JSONResponse(json.loads(json.dumps(JOBS_STATE[jid])))


@app.get('/api/jobs')
def jobs():
    with LOCK:
        rows = sorted(JOBS_STATE.values(), key=lambda s: -s.get('created', 0))[:40]
        return [dict(id=s['id'], text=s['text'], scene=s['scene'], status=s.get('status'), after=s.get('after'),
                     chain=s.get('chain') or [s['text']], base=s.get('base'),
                     planner=s.get('planner') or ('run8' if s.get('change_ov') else 'palette'),
                     emotion=(s.get('plan') or {}).get('emotion')) for s in rows]


@app.get('/api/job/{jid}/ply')
def ply(jid: str):
    """The edited scene as a 3DGS PLY: HY rows outside the planned surfaces unchanged, the planned surfaces as their
    in-plane children with the solved colours (each edit's own split, same as the renders)."""
    with LOCK:
        if jid not in JOBS_STATE or JOBS_STATE[jid].get('status') != 'done': raise HTTPException(404)
        sc_name = JOBS_STATE[jid]['scene']
    p = JOBS / jid / f'{sc_name}_情感编辑.ply'
    if not p.exists():
        if sc_name not in SCENE_OBJ: raise HTTPException(409, 'scene not loaded; open it in the page first')
        sc = SCENE_OBJ[sc_name]
        with torch.inference_mode():
            patches = load_state(sc, jid)
            if patches is None: raise HTTPException(409, 'state does not fit the loaded scene')
            jc = StateCloud(sc, patches)
        x = load_ply(sc.src)
        keep = np.ones(len(x), bool)
        for q in patches: keep[sc.E0[q['rows']]] = False
        base = x[keep]; n = jc.N - jc.nfix
        ch = np.zeros(n, x.dtype)
        P = jc.means[jc.nfix:].cpu().numpy(); Sx = jc.scales[jc.nfix:].cpu().numpy(); Qq = jc.quats[jc.nfix:].cpu().numpy()
        O = jc.op[jc.nfix:].cpu().numpy().astype(np.float64); par = jc.cparent.cpu().numpy()
        dc = jc.col[jc.nfix:, 0, :].cpu().numpy()
        for i, k in enumerate('xyz'): ch[k] = P[:, i]
        for i in range(3): ch[f'scale_{i}'] = np.log(Sx[:, i]); ch[f'f_dc_{i}'] = dc[:, i].astype(np.float32)
        for i in range(4): ch[f'rot_{i}'] = Qq[:, i]
        ch['opacity'] = np.log(O / (1 - O))
        for nme in x.dtype.names:
            if nme.startswith('f_rest') or nme in ('nx', 'ny', 'nz'): ch[nme] = x[nme][par]
        save_ply(p, np.concatenate([base, ch]))
    return FileResponse(p, filename=p.name)


def load_history():
    for f in sorted(JOBS.glob('*/作业.json')):
        try:
            s = json.loads(f.read_text())
            if s.get('status') == 'done': JOBS_STATE[s['id']] = s
        except Exception:
            pass
    for f in sorted(RUN8_HIST.glob('*.json')):
        try:
            s = json.loads(f.read_text())
            if s.get('status') == 'done': RUN8_STATE[s['id']] = s
        except Exception:
            pass


if __name__ == '__main__':
    import uvicorn
    load_history()
    threading.Thread(target=worker, daemon=True).start()
    log('serving on 127.0.0.1:%d' % PORT)
    uvicorn.run(app, host='127.0.0.1', port=PORT, log_level='warning')
