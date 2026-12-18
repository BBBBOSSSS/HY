# -*- coding: utf-8 -*-
"""延伸编辑：同一条编辑指令，把 2D 编辑从锚点视角延伸到全景其余方向。

只动锚点窗口外的行（零空间）：这些行在锚点视角里看不见，所以锚点渲染不变。
不再细分、不再动透明度 —— 直接把零空间行在侧视相机上重解颜色（DC），保持 HY 原有的点子密度，
所以侧视渲染不会被"糊成一块"。

三阶段跑，避免 SAM3 与大体量云同时占显存：A 渲染侧视原图 → B 逐视角 SAM3+2D 编辑 → C 颜色求解。

用法：延伸编辑91982.py <scene> <base_job> <out_id> [方位,...]
输出：运行/作业/<out_id>/延伸.npz（rows + dc 覆盖）、延伸_对比.json、侧_*_{关,开,GT,目标}.jpg
"""
import sys, os, json, math, time, types
from pathlib import Path
import numpy as np, torch
from PIL import Image
import 服务91982 as S
from qwen91942 import register

name, jid, oid = sys.argv[1], sys.argv[2], sys.argv[3]
AZS = [float(a) for a in sys.argv[4].split(',')] if len(sys.argv) > 4 else [-90., -135., 180., 135., 90.]
D = S.JOBS / oid; D.mkdir(parents=True, exist_ok=True)
JOBD = S.JOBS / jid
meta = json.loads((JOBD / '作业.json').read_text())
FOUND = meta['found']; PROMPT = meta['prompt']; SEED = int(meta.get('seed', 0))
STEPS = int(os.environ.get('EXT_STEPS', 90))
SMIN = float(os.environ.get('EXT_SMIN', 3.))   # 编辑低通的最小尺度（像素）；点云承载不了的花纹在这里被抹成色调
ITER = int(os.environ.get('EXT_ITER', 4))      # 迭代校正轮数：渲染→量残差→按足迹摊回行颜色
SMAX = float(os.environ.get('EXT_SMAX', 48.))  # 足迹大于这个（像素）的行不参与；默认不排除（平滑场下大点按足迹均值改色，不再单独跳出来）
SIG = float(os.environ.get('EXT_SIG', 24.))    # 色调场的低通尺度（像素）：目标改动场在这个尺度上归一化卷积，只留色调、不留花纹

t0 = time.time()
sc = S.Scene(name)
S._DET[name] = None
N = sc.cloud.N
base = S.load_state(sc, jid)
assert base is not None
print('scene %s, %d rows, base %d patches' % (name, N, len(base)), flush=True)

up = -sc.c0[:3, 1].astype(np.float64); up /= np.linalg.norm(up)
fwd = sc.c0[:3, 2].astype(np.float64); fwd -= up * float(np.dot(fwd, up)); fwd /= np.linalg.norm(fwd)
right = np.cross(fwd, up); right /= np.linalg.norm(right)


def azel(cc):
    f = cc[:3, 2].astype(np.float64)
    return (math.degrees(math.atan2(float(np.dot(f, right)), float(np.dot(f, fwd)))),
            math.degrees(math.asin(max(-1., min(1., float(np.dot(f, up)))))))


RING = []
for nm in sorted(n for n in sc.cams if n.startswith('panorama_')):
    c2w, k = sc.pose(nm)
    if abs(azel(c2w)[1]) < 3: RING.append((nm, c2w))
picks = []
for az in AZS:
    best = min(RING, key=lambda c_: abs(((azel(c_[1])[0] - az + 180) % 360) - 180))
    picks.append((az, best[0], best[1]))
    print('target %+6.1f -> %s (az %+6.1f)' % (az, best[0], azel(best[1])[0]), flush=True)

KW, KH = S.W0, S.H0
KK = sc.k0
keep = np.ones(N, bool)
for p in base: keep[sc.E0[p['rows']]] = False
KP = -np.ones(N, np.int64); KP[keep] = np.arange(int(keep.sum()))    # 全云行号 -> StateCloud 行下标


def view_vis(cc):
    v = np.matmul(sc.cloud.xyz - cc[:3, 3], cc[:3, :3]); z = v[:, 2]; zz = np.maximum(z, 1e-6)
    u = v[:, 0] / zz * KK[0, 0] + KK[0, 2]; q = v[:, 1] / zz * KK[1, 1] + KK[1, 2]
    inb = (z > .02) & (u >= 0) & (u < KW) & (q >= 0) & (q < KH)
    ui = np.clip(np.floor(u), 0, KW - 1).astype(np.int32); qi = np.clip(np.floor(q), 0, KH - 1).astype(np.int32)
    with torch.inference_mode():
        o, _ = sc.cloud.render(cc, KK, KW, KH, depth=True)
    Dd = o[..., 3].cpu().numpy()
    rel = np.where(Dd[qi, ui] > 0, (z - Dd[qi, ui]) / np.maximum(Dd[qi, ui], 1e-6), np.inf)
    # 掠射面上，高斯中心常落在窗框/桌椅这些更近的东西上（rel 远大于 0），但它本身仍露在遮挡物旁边。
    # 只挡住"明显在更前面"的行（rel < −25%），不再要求它必须是最前面那层 —— 否则 −100° 那种斜看墙面会整片判成不可见。
    return inb & (rel >= -.25), inb, ui, qi, Dd


def segment_img(img_u8, prompts):
    pil = Image.fromarray(img_u8)
    pix = S.M.sproc(images=pil, return_tensors='pt').pixel_values.to(S.AUX, torch.bfloat16)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        vis = S.M.snet.get_vision_features(pixel_values=pix)
    out = {}
    for p in prompts:
        args = S.M.sproc(images=pil, text=p, return_tensors='pt').to(S.AUX); del args['pixel_values']
        with torch.autocast('cuda', dtype=torch.bfloat16):
            res = S.M.sproc.post_process_instance_segmentation(S.M.snet(vision_embeds=vis, **args), threshold=.3,
                                                               mask_threshold=.5, target_sizes=[(KH, KW)])[0]
        out[p] = res['masks'].any(0).cpu().numpy() if len(res['scores']) else np.zeros((KH, KW), bool)
    return out


class Aug:
    pass


KEEP_ROWS = np.nonzero(keep)[0]


def build_state(patches, ovr):
    """ovr: [(全云行号, ΔDC)]。编辑量同时写到这些行和它们的细节层子点 ——
    v19 细节重建层在侧视角往往占 7 成以上不透明度，只改父行等于没改。"""
    jc = S.StateCloud(sc, patches)
    st = Aug()
    st.means, st.quats, st.scales, st.op = jc.means, jc.quats, jc.scales, jc.op
    st.N = jc.N; st.sh = jc.sh; st.col = jc.col
    st.ndet = int(getattr(jc, 'ndet', 0) or 0)          # 末尾追加的 v19 细节子点
    st.det0 = jc.N - st.ndet                            # 细节子点在状态里的起始行
    if ovr:
        col = jc.col.clone()
        dl = torch.zeros((N, 3), dtype=torch.float32, device=S.AUX)
        for rw, d in ovr:
            dl[torch.as_tensor(rw, device=S.AUX)] = d
        col[:jc.nfix, 0, :] += dl[KEEP_ROWS]
        cp = getattr(jc, 'cparent', None)
        if cp is not None and len(cp):
            col[jc.nfix:, 0, :] += dl[cp]      # 补丁子行父行已被接管(Δ=0)，细节子点跟随零空间父行
        st.col = col
        del dl
    st.render = types.MethodType(S.Cloud.render, st)
    st.colors_with = types.MethodType(S.Cloud.colors_with, st)
    return st


def drop_state(st):
    """把一卷状态彻底放掉。build_state 用 types.MethodType 绑了 render，st.render.__self__ 又指回 st，
    形成引用环 —— 只 del 掉引用计数回收不了，得先断开绑定，否则每建一次就漏 0.6 GB（5 视角必 OOM）。"""
    if st is None: return
    st.render = None; st.colors_with = None
    for k in ('means', 'quats', 'scales', 'op', 'col'):
        setattr(st, k, None)
    torch.cuda.empty_cache()


def screen_geom(st, idx_t, cc):
    """每个高斯在这个相机上的屏幕中心 (u,q)、主轴屏幕方向与主轴 1σ 半径（像素）。"""
    M = st.means[idx_t]; Q = st.quats[idx_t]; SC = st.scales[idx_t]
    w, x, y, z = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
    Rq = torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
    R0 = torch.as_tensor(cc[:3, :3], dtype=torch.float32, device=S.AUX)
    t0_ = torch.as_tensor(cc[:3, 3], dtype=torch.float32, device=S.AUX)
    v = torch.matmul(M - t0_, R0); zc = v[:, 2].clamp_min(1e-4)
    axes = torch.matmul(R0, Rq)
    fx, fy = KK[0, 0], KK[1, 1]
    g = []
    for a in range(3):
        d = axes[:, :, a]
        du = d[:, 0] - v[:, 0] / zc * d[:, 2]
        dv = d[:, 1] - v[:, 1] / zc * d[:, 2]
        g.append(SC[:, a][:, None] * torch.stack([du * fx / zc, dv * fy / zc], -1))
    G = torch.stack(g, 1)
    a_ = (G ** 2).sum(-1).argmax(1)
    gm = torch.gather(G, 1, a_[:, None, None].expand(-1, 1, 2))[:, 0]
    sig = gm.norm(dim=1)
    dirv = gm / sig[:, None].clamp_min(1e-6)
    uu = (v[:, 0] / zc * fx + KK[0, 2]).floor().clamp(0, KW - 1).long()
    qq = (v[:, 1] / zc * fy + KK[1, 2]).floor().clamp(0, KH - 1).long()
    return uu, qq, dirv, sig


def foot_sig(idx_np, cc, step=800000):
    """分块算每个行足迹的主轴 1σ 半径（像素）。候选行现在是全部零空间行（数百万），整块算会爆显存。"""
    out = np.zeros(len(idx_np), np.float32)
    R0 = torch.as_tensor(cc[:3, :3], dtype=torch.float32, device=S.AUX)
    t0_ = torch.as_tensor(cc[:3, 3], dtype=torch.float32, device=S.AUX)
    fx, fy = KK[0, 0], KK[1, 1]
    M_, Q_, SC_ = sc.cloud.means, sc.cloud.quats, sc.cloud.scales
    for s0 in range(0, len(idx_np), step):
        ii = torch.as_tensor(idx_np[s0:s0 + step], device=S.AUX)
        M = M_[ii]; Q = Q_[ii]; SC = SC_[ii]
        w, x, y, z_ = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
        Rq = torch.stack([
            torch.stack([1 - 2 * (y * y + z_ * z_), 2 * (x * y - w * z_), 2 * (x * z_ + w * y)], -1),
            torch.stack([2 * (x * y + w * z_), 1 - 2 * (x * x + z_ * z_), 2 * (y * z_ - w * x)], -1),
            torch.stack([2 * (x * z_ - w * y), 2 * (y * z_ + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
        v = torch.matmul(M - t0_, R0); zc = v[:, 2].clamp_min(1e-4)
        axes = torch.matmul(R0, Rq)
        g = []
        for a in range(3):
            d = axes[:, :, a]
            du = d[:, 0] - v[:, 0] / zc * d[:, 2]
            dv = d[:, 1] - v[:, 1] / zc * d[:, 2]
            g.append(SC[:, a][:, None] * torch.stack([du * fx / zc, dv * fy / zc], -1))
        G = torch.stack(g, 1)
        sig = torch.gather(G, 1, (G ** 2).sum(-1).argmax(1)[:, None, None].expand(-1, 1, 2))[:, 0].norm(dim=1)
        out[s0:s0 + step] = sig.cpu().numpy()
    return out


def foot_area(idx_np, cc, step=800000):
    """每个行投影到该相机上的椭圆面积（像素²）= sqrt(det(G G^T))；G 是 2×3 屏幕雅可比。"""
    out = np.zeros(len(idx_np), np.float32)
    R0 = torch.as_tensor(cc[:3, :3], dtype=torch.float32, device=S.AUX)
    t0_ = torch.as_tensor(cc[:3, 3], dtype=torch.float32, device=S.AUX)
    fx, fy = KK[0, 0], KK[1, 1]
    M_, Q_, SC_ = sc.cloud.means, sc.cloud.quats, sc.cloud.scales
    for s0 in range(0, len(idx_np), step):
        ii = torch.as_tensor(idx_np[s0:s0 + step], device=S.AUX)
        M = M_[ii]; Q = Q_[ii]; SC = SC_[ii]
        w, x, y, z_ = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
        Rq = torch.stack([
            torch.stack([1 - 2 * (y * y + z_ * z_), 2 * (x * y - w * z_), 2 * (x * z_ + w * y)], -1),
            torch.stack([2 * (x * y + w * z_), 1 - 2 * (x * x + z_ * z_), 2 * (y * z_ - w * x)], -1),
            torch.stack([2 * (x * z_ - w * y), 2 * (y * z_ + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)
        v = torch.matmul(M - t0_, R0); zc = v[:, 2].clamp_min(1e-4)
        axes = torch.matmul(R0, Rq)
        g = []
        for a in range(3):
            d = axes[:, :, a]
            du = d[:, 0] - v[:, 0] / zc * d[:, 2]
            dv = d[:, 1] - v[:, 1] / zc * d[:, 2]
            g.append(SC[:, a][:, None] * torch.stack([du * fx / zc, dv * fy / zc], -1))
        cr = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        det = cr(g[0], g[1]) ** 2 + cr(g[0], g[2]) ** 2 + cr(g[1], g[2]) ** 2
        out[s0:s0 + step] = torch.sqrt(det.clamp_min(0.)).cpu().numpy()
    return out


names = [it['target'] for it in FOUND]
print('targets', names, '| prompt:', PROMPT[:110], flush=True)

# ---- A: 侧视原始渲染 + 可见性 ----
FAST = os.environ.get('EXT_FAST') == '1'          # 只重跑相位 C：复用 缓存_*.npz（相位 A/B 的结果）
CACHE = FAST or os.environ.get('EXT_CACHE') == '1'
cpath = lambda a_: D / ('缓存_%+05d.npz' % int(round(a_)))
INFO = {}
for az, cam, cc in picks:
    vis, inb, ui, qi, Dd = view_vis(cc)
    ax_ = round(azel(cc)[0], 1)
    cp_ = cpath(ax_)
    if CACHE and cp_.exists():
        z = np.load(cp_)
        INFO[cam] = dict(az=ax_, cc=cc, vis=vis, inb=inb, ui=ui, qi=qi, Dd=Dd, cur=z['cur'], tgt=z['tgt'], U=z['U'],
                         Wm=z['Wm'], skip=bool(z['skip']), cached=True)
        print('A az %+6.1f  cached (skip=%s)' % (ax_, bool(z['skip'])), flush=True)
        continue
    with torch.inference_mode():
        st = build_state(base, []); cur = S.u8(st.render(cc, KK, KW, KH)[0]); drop_state(st)
    torch.cuda.empty_cache()
    INFO[cam] = dict(az=ax_, cc=cc, vis=vis, inb=inb, ui=ui, qi=qi, Dd=Dd, cur=cur)
    S.save_jpg(cur, D / ('侧_%+05d_原.jpg' % int(round(ax_))), 92)
    print('A az %+6.1f  base rendered' % ax_, flush=True)

# ---- B: 同一指令的 2D 编辑（不持有大云） ----
needB = [INFO[cam] for az, cam, cc in picks if not INFO[cam].get('cached')]
if needB:
    S.M.load_small(); S.M.load_big()
for az, cam, cc in picks:
    it = INFO[cam]
    if it.get('cached'): continue
    seg = segment_img(it['cur'], names)
    U = np.zeros((KH, KW), bool)
    for n_ in names: U |= seg.get(n_, np.zeros((KH, KW), bool))
    U = S.ndimage.binary_dilation(U, iterations=4) if U.any() else U
    it['U'] = U
    if U.sum() < 400:
        it['skip'] = True; print('B az %+6.1f  mask too small %d' % (it['az'], U.sum()), flush=True)
        if CACHE:
            np.savez_compressed(cpath(it['az']), cur=it['cur'], tgt=it['cur'], U=U, Wm=np.zeros((KH, KW), np.float32), skip=True)
        continue
    Wm = np.clip(S.ndimage.gaussian_filter(U.astype(np.float32), 1.5) * 1.6, 0, 1)[..., None]
    it['Wm'] = Wm[..., 0].astype(np.float32)        # 掩码软权：相位 C 用它做归一化卷积（只取掩码内的色调）
    cur = it['cur']; ed_r = cur.copy()
    for (y0, y1, x0, x1), own in S.zoom_boxes(U):
        crop = cur[y0:y1, x0:x1]
        enc = S.M.encode(Image.fromarray(crop), PROMPT)
        e = np.asarray(S.M.denoise(Image.fromarray(crop), enc, SEED, slot=0).convert('RGB'), np.uint8)
        _, e = register(e, crop, own[y0:y1, x0:x1].astype(np.float32))
        o = own[y0:y1, x0:x1]
        ed_r[y0:y1, x0:x1][o] = e[o]
    tgt = np.clip(np.rint(Wm * ed_r.astype(np.float32) + (1 - Wm) * cur.astype(np.float32)), 0, 255).astype(np.uint8)
    it['tgt'] = tgt
    S.save_jpg(ed_r, D / ('侧_%+05d_二维.jpg' % int(round(it['az']))), 90)
    S.save_jpg(tgt, D / ('侧_%+05d_目标.jpg' % int(round(it['az']))), 90)
    if CACHE:
        np.savez_compressed(cpath(it['az']), cur=cur, tgt=tgt, U=U, Wm=Wm[..., 0].astype(np.float32), skip=False)
    print('B az %+6.1f  mask %.0f px, edited' % (it['az'], U.sum()), flush=True)
    del seg, Wm, ed_r
    try:
        S.M.park()                    # Qwen 权重回主机锁页内存：下一视角只剩 SAM3，卡上也要留出给别人的余量
    except Exception as e:
        print('park:', e, flush=True)
    torch.cuda.empty_cache()          # 上一视角的 Qwen 激活不释放，下一视角 SAM3 会 OOM

if needB:
    try:
        S.M.unload_big()
    except Exception as e:
        print('unload_big:', e, flush=True)
torch.cuda.empty_cache()

# ---- C: 零空间行直接重解颜色 ----

def child_reveal(cc):
    """锚点补丁子行在这台相机上吃掉多少 —— 返回剩下的透射率 (1 − 子行 alpha)。"""
    st_ = build_state(base, [])
    nb_ = int(keep.sum())
    op_ = st_.op.clone(); op_[:nb_] = 0.
    st_.op = op_
    with torch.inference_mode():
        _, a_ = st_.render(cc, KK, KW, KH)
    drop_state(st_)
    torch.cuda.empty_cache()
    return np.clip(1. - a_.cpu().numpy(), .35, 1.)


ovr, log = [], []
OWN = {}                                             # cam -> 该视角单独的 (rows, dlt)，诊断 EXT_OWN 用
SIGO = {}                                            # cam -> 该视角解出行的屏幕足迹 σ（像素），融合加权用
GVO = {}                                             # cam -> 该视角解出行的逐行增益 g，融合加权用
OVC = []                                             # ovr 各元素对应的相机名（顺序一致）
REUSE = os.environ.get('EXT_REUSE') == '1'           # 复用本作业目录里已有的 解_*.npz（跳过求解，只重跑合并/报告）
FIELD = os.environ.get('EXT_SOLVE', 'field') == 'field'   # 默认：多视角联合解三维色调场 + 最佳视角细节层；EXT_SOLVE=rows 走旧的逐视角解+合并


def tone_field(it):
    """目标改动场 Df：2D 目标 − 基础渲染，在掩码软权内做尺度 SIG 的归一化卷积 —— 只留色调，不留花纹。"""
    w = it['Wm'].astype(np.float32)
    T = it['tgt'].astype(np.float32) / 255. - it['cur'].astype(np.float32) / 255.
    num = np.stack([S.ndimage.gaussian_filter(w * T[..., c], SIG) for c in range(3)], -1)
    den = S.ndimage.gaussian_filter(w, SIG)
    return ((num / np.maximum(den, 1e-3)[..., None]) * (w * np.clip(den / .35, 0, 1))[..., None]).astype(np.float32)


for az, cam, cc in picks:
    it = INFO[cam]; ax_ = it['az']; t1 = time.time()
    if it.get('skip'):
        log.append(dict(az=ax_, cam=cam, mask=int(it['U'].sum()), rows=0, skipped=True)); continue
    if FIELD:
        UMIN = float(os.environ.get('EXT_UMIN', .0025))
        if UMIN > 0:
            # SAM 的"墙"在书架背板、柜门缝里常碎成一堆小斑点，2D 编辑就在这些斑点上点橙点、贴半片叶子 ——
            # 进三维就是满书架的碎色块（断断续续）。小于画幅 UMIN 的连通块不当编辑区：目标在那里退回原图。
            lab_, nl_ = S.ndimage.label(it['U'])
            if nl_:
                sz_ = S.ndimage.sum(np.ones(lab_.shape, np.float32), lab_, np.arange(1, nl_ + 1))
                small_ = np.isin(lab_, np.nonzero(sz_ < UMIN * KW * KH)[0] + 1)
                if small_.any():
                    U2_ = it['U'] & ~small_
                    W2_ = np.clip(S.ndimage.gaussian_filter(U2_.astype(np.float32), 1.5) * 1.6, 0, 1)
                    cur_ = it['cur'].astype(np.float32)
                    it['tgt'] = np.clip(np.rint(W2_[..., None] * it['tgt'].astype(np.float32) + (1 - W2_[..., None]) * cur_), 0, 255).astype(np.uint8)
                    print('C az %+6.1f  掩码去碎斑 %d 块 %d px（保留 %d px）' % (ax_, int((sz_ < UMIN * KW * KH).sum()), int(small_.sum()), int(U2_.sum())), flush=True)
                    it['U'] = U2_; it['Wm'] = W2_.astype(np.float32)
        it['Df'] = tone_field(it)
        log.append(dict(az=ax_, cam=cam, mask=int(it['U'].sum()), rows=0, children=0, field=True))
        continue
    dpath_ = D / ('解_%+05d.npz' % int(round(ax_)))
    if REUSE and dpath_.exists():
        z_ = np.load(dpath_)
        rz_ = z_['rows'].astype(np.int64)[z_['use']]; dz_ = z_['dc'][z_['use']].astype(np.float32)
        dt_ = torch.as_tensor(dz_, device=S.AUX)
        ovr.append((rz_, dt_)); OWN[cam] = (rz_, dt_); OVC.append(cam)
        if 'sig' in z_.files and len(z_['sig']) == len(z_['rows']):
            SIGO[cam] = z_['sig'][z_['use']].astype(np.float32)
        if 'g' in z_.files and len(z_['g']) == len(z_['rows']):
            GVO[cam] = z_['g'][z_['use']].astype(np.float32)
        w_ = it['Wm'].astype(np.float32); cur_ = it['cur'].astype(np.float32) / 255.; tgf_ = it['tgt'].astype(np.float32) / 255.
        T_ = tgf_ - cur_
        num_ = np.stack([S.ndimage.gaussian_filter(w_ * T_[..., c], SIG) for c in range(3)], -1)
        den_ = S.ndimage.gaussian_filter(w_, SIG)
        it['Df'] = ((num_ / np.maximum(den_, 1e-3)[..., None]) * (w_ * np.clip(den_ / .35, 0, 1))[..., None]).astype(np.float32)
        log.append(dict(az=ax_, cam=cam, mask=int(it['U'].sum()), rows=int(len(rz_)), children=0, reused=True))
        print('C az %+6.1f  复用已存解 %d rows' % (ax_, len(rz_)), flush=True)
        continue
    if os.environ.get('EXT_PROBE') == '1':
        # 诊断：分别给「基础行」「v19 细节子点」加 0.9，量各自在编辑区里能兑现多少
        U0 = it['U']; b0 = it['cur'].astype(np.float32)
        for gname in ['base', 'det', 'all']:
            stp = build_state(base, ovr)
            with torch.inference_mode():
                if gname in ('det', 'all'): stp.col[stp.det0:, 0, :] += .9
                if gname in ('base', 'all'): stp.col[:stp.det0, 0, :] += .9
                im_, _ = stp.render(cc, KK, KW, KH)
            d_ = np.abs(im_.clamp(0, 1).cpu().numpy() * 255. - b0)[U0].mean()
            print('PROBE %s az %+6.1f 区内变化 %.2f/255  (基础 %d 行, 细节 %d 行)' % (gname, ax_, d_, stp.det0, stp.ndet), flush=True)
            drop_state(stp)
        continue
    U, inb, ui, qi = it['U'], it['inb'], it['ui'], it['qi']
    # 候选 = 投影在画面内的全部零空间行（不再按"中心在不在掩码里 / 足迹覆盖够不够 / 足迹大不大"硬筛）。
    # 每行该改多少由它足迹内平滑色调场的均值决定：足迹越靠掩码外均值越小，骑在窗框、书架边上的行
    # 自然只改一部分 —— 硬筛造成的整块缺口和渗边都会消失，边界过渡由足迹大小决定。
    V = it['vis'] if os.environ.get('EXT_VIS', '1') == '1' else inb
    rows = np.nonzero(inb & V & (~sc.win | (os.environ.get('EXT_WIN') == '1')))[0]
    idx = KP[rows]; ok = idx >= 0
    rows, idx = rows[ok], idx[ok]
    if len(rows) < 500:
        log.append(dict(az=ax_, cam=cam, mask=int(U.sum()), rows=int(len(rows)), skipped=True)); continue
    # 目标改动场 Df：2D 目标 − 基础渲染，在掩码软权 w 内做尺度 SIG 的归一化卷积 —— 只留色调，不留花纹。
    # 点云的行足迹多在 2~6 px，承载不了 10~20 px 的枝叶花纹；追逐像素花纹只会让每行各行其是、
    # 画面上出现一块块云斑（w9 的断断续续）。平滑场在掩码外为 0，边界按掩码软边收口。
    w = it['Wm'].astype(np.float32)
    cur = it['cur'].astype(np.float32) / 255.
    tgf = it['tgt'].astype(np.float32) / 255.
    T = tgf - cur
    num = np.stack([S.ndimage.gaussian_filter(w * T[..., c], SIG) for c in range(3)], -1)
    den = S.ndimage.gaussian_filter(w, SIG)
    Df = (num / np.maximum(den, 1e-3)[..., None]) * (w * np.clip(den / .35, 0, 1))[..., None]
    Df = Df.astype(np.float32)
    it['Df'] = Df
    uu_ = ui[rows].astype(np.int64); qq_ = qi[rows].astype(np.int64)
    sig_ = np.clip(np.maximum(foot_sig(rows, cc), SMIN), SMIN, 48.)     # foot_sig 取 sc.cloud 几何 → 用全云行号
    live = sig_ <= SMAX
    rows, idx, uu_, qq_, sig_ = rows[live], idx[live], uu_[live], qq_[live], sig_[live]
    LVM = float(os.environ.get('EXT_LVMAX', 48.))
    LV = np.array(sorted({SMIN, SMIN * 1.6, SMIN * 2.6, min(SMIN * 4.3, LVM), min(SMIN * 7., LVM),
                          min(SMIN * 11., LVM), LVM}), np.float32)  # 每行按足迹选低通层级

    def samp(im):                                     # 画面场 → 每行足迹内的均值（在行中心取值）
        out = np.zeros((len(rows), 3), np.float32)
        for i_, s_ in enumerate(LV):
            mm = sL[i_]
            if len(mm):
                out[mm] = S.ndimage.gaussian_filter(im, (float(s_), float(s_), 0))[qq_[mm], uu_[mm]]
        return out

    lv = np.argmin(np.abs(np.log(sig_[:, None]) - np.log(LV[None])), 1)
    sL = [np.nonzero(lv == i_)[0] for i_ in range(len(LV))]
    d0 = samp(Df)                                       # 初始解：每行 = 足迹内平滑色调场的均值
    keep_ = np.abs(d0).max(1) > .5 / 255.             # 足迹不碰编辑区的行 Δ≈0，不参与
    rows, idx, uu_, qq_, lv, d0, sig_ = rows[keep_], idx[keep_], uu_[keep_], qq_[keep_], lv[keep_], d0[keep_], sig_[keep_]
    sL = [np.nonzero(lv == i_)[0] for i_ in range(len(LV))]
    dlt = torch.as_tensor(d0 / S.C0, device=S.AUX).clamp(-1.4, 1.4)
    stk = build_state(base, [(rows, dlt)])
    with torch.no_grad():
        img, _ = stk.render(cc, KK, KW, KH)
        img = img.clamp(0, 1)
    drop_state(stk)
    Mi = S.ndimage.binary_erosion(U, iterations=6)
    # 迭代校正 + 逐行定标：残差按足迹摊回行颜色后，画面上实际兑现多少取决于这一行在遮挡链里占的份额，
    # 所以每轮先试渲一次，在每行自己的屏幕位置量出"给它多少、画面动多少"，逐行反解增益。
    for k_ in range(ITER):
        res = Df - (img.cpu().numpy() - cur)            # 残差在整个画面上算：掩码外的渗色也拉回来
        r_in = float(np.abs(res)[Mi].mean() * 255.)
        r_out = float(np.abs(res)[~U].mean() * 255.)
        p = samp(res)
        stk = build_state(base, [(rows, (dlt + torch.as_tensor(p / S.C0, device=S.AUX)).clamp(-4., 4.))])
        with torch.no_grad():
            pr, _ = stk.render(cc, KK, KW, KH)
            pr = pr.clamp(0, 1)
        drop_state(stk)
        sd = samp((pr - img).cpu().numpy())            # 每行：给它 p，画面在自己的位置动多少
        n2 = (sd * sd).sum(1); t2 = np.abs(sd).max(1)
        g = np.where(t2 > .3 / 255., (p * sd).sum(1) / np.maximum(n2, 1e-10), 0.)
        g = np.clip(g, .3, 2.5)
        dlt = (dlt + torch.as_tensor(p * g[:, None] / S.C0, device=S.AUX)).clamp(-1.4, 1.4)
        stk = build_state(base, [(rows, dlt)])
        with torch.no_grad():
            img, _ = stk.render(cc, KK, KW, KH)
            img = img.clamp(0, 1)
        drop_state(stk)
        clip = float(((img <= 0.) | (img >= 1.)).float().mean() * 100)
        print('  it%d 区内残差 %.2f/255 区外 %.2f  g中位 %.2f (0 的占 %.0f%%)  行Δ中位 %.0f/255  饱和 %.1f%%' % (
            k_, r_in, r_out, float(np.median(g[g > 0])) if (g > 0).any() else 0.,
            100 * float((g == 0).mean()), 255 * S.C0 * float(dlt.abs().median()), clip), flush=True)
    img_np = img.cpu().numpy()
    ps_ = float(-10 * np.log10(((img_np - tgf) ** 2).mean()))                 # 与 2D 目标逐像素 psnr（花纹不可达，仅记录）
    ps_tone = float(-10 * np.log10(((img_np - cur - Df) ** 2).mean()))         # 与平滑色调场的吻合度
    use = (255 * S.C0 * dlt.abs()).max(1).values.cpu().numpy() > .75
    use_t = torch.as_tensor(use, device=S.AUX)
    ovr.append((rows[use], dlt[use_t]))
    OWN[cam] = (rows[use], dlt[use_t]); OVC.append(cam)
    GVO[cam] = np.asarray(g, np.float32)[use]
    if os.environ.get('EXT_DUMP') == '1':               # 诊断：存逐视角解（行号、ΔDC、逐行增益、屏幕位置）
        np.savez_compressed(D / ('解_%+05d.npz' % int(round(ax_))), rows=rows.astype(np.int32),
                            dc=dlt.detach().cpu().numpy().astype(np.float16), use=use, g=np.asarray(g, np.float32),
                            uu=uu_.astype(np.int16), qq=qq_.astype(np.int16), sig=sig_.astype(np.float16))
    log.append(dict(az=ax_, cam=cam, mask=int(U.sum()), rows=int(use.sum()), children=0,
                    psnr=round(ps_, 2), ps_tone=round(ps_tone, 2), sec=round(time.time() - t1, 1)))
    print('C az %+6.1f  %d rows recoloured, side psnr %.2f, tone %.2f dB, %.0fs' % (
        ax_, int(use.sum()), ps_, ps_tone, time.time() - t1), flush=True)

def field_solve():
    """多视角联合最小二乘：ΔRGB_i = gate_i · F(x_i)，F 是三维体素格上的三线性场。
    逐视角独立解的毛病都出在"每行各自定值"：同一块墙前后几层高斯、左右邻居各解各的，画面上就是斑驳
    （断断续续）；各视角解再合并，又在重叠带互相抵消、在单/多视角交界留下直边（过渡差）。
    场在三维里连续：同一位置的所有层、所有视角共用一个颜色偏移，斑驳与接缝从参数化上就不存在；
    幅度由所有视角的渲染残差联合拟合（不是事后平均）；gate 由多视角 SAM 掩码投票给出物体边界。"""
    import torch.nn.functional as TF
    from gsplat.cuda._wrapper import spherical_harmonics as _shf
    t_ = time.time()
    jc = S.StateCloud(sc, base)
    views = [(cam, cc, INFO[cam]) for az, cam, cc in picks if not INFO[cam].get('skip')]
    xyz = sc.cloud.xyz
    # 1) 归属投票：只在"行深度贴着渲染表面"的视角里投（被书架挡住的墙行不投），票 = 行中心处软化掩码值
    REL0 = float(os.environ.get('EXT_FREL0', -.08)); REL1 = float(os.environ.get('EXT_FREL1', .12))
    vn = np.zeros(N, np.float32); vd = np.zeros(N, np.float32)
    for cam, cc, it in views:
        z = np.matmul(xyz - cc[:3, 3], cc[:3, 2])
        dd = it['Dd'][it['qi'], it['ui']]
        rel = np.where(dd > 0, (z - dd) / np.maximum(dd, 1e-6), np.inf)
        sv = it['inb'] & (rel > REL0) & (rel < REL1)
        Ub = S.ndimage.gaussian_filter(it['U'].astype(np.float32), 2.)
        vn += np.where(sv, Ub[it['qi'], it['ui']], 0.).astype(np.float32); vd += sv
        del z, dd, rel, sv
    mv = vn / np.maximum(vd, 1e-6)
    G0 = float(os.environ.get('EXT_FG0', .25)); G1 = float(os.environ.get('EXT_FG1', .6))
    gt_ = np.clip((mv - G0) / (G1 - G0), 0, 1); gt_ = gt_ * gt_ * (3 - 2 * gt_)
    R = np.nonzero((gt_ > 0) & (vd > 0) & (KP >= 0) & ~sc.win)[0]
    P = np.asarray(xyz[R], np.float32)
    lo = np.percentile(P, .2, 0); hi = np.percentile(P, 99.8, 0)
    inr = np.all((P >= lo) & (P <= hi), 1)
    R, P = R[inr], P[inr]
    gate = gt_[R].astype(np.float32)
    # 2) 体素格（x,y,z ↔ grid_sample 的 W,H,D；align_corners=True 时 ±1 对应首末格点）
    h = float(os.environ.get('EXT_FVOX', .08))
    ext_ = hi - lo
    while np.prod(np.ceil(ext_ / h) + 3) > 1.2e7: h *= 1.25
    dims = (np.ceil(ext_ / h) + 3).astype(np.int64)
    lo_g = (lo - h).astype(np.float32)
    span = (h * (dims - 1)).astype(np.float32)
    coords = torch.as_tensor(2 * (P - lo_g) / span - 1, device=S.AUX).view(1, 1, 1, -1, 3)
    occ = float(len(np.unique(np.floor((P - lo_g) / h).astype(np.int64), axis=0)))
    F = torch.zeros((1, 3, int(dims[2]), int(dims[1]), int(dims[0])), device=S.AUX, requires_grad=True)
    print('场：%d 行（gate>0.5 的 %d），格 %.1f cm %s，占用 %d 格，%.0fs' % (
        len(R), int((gate > .5).sum()), h * 100, tuple(int(x) for x in dims), occ, time.time() - t_), flush=True)
    # 3) 行 → 状态行（含跟随父行的子点）
    ist = torch.as_tensor(KP[R], device=S.AUX)
    gate_t = torch.as_tensor(gate, device=S.AUX)[:, None]
    chi = chs = None
    cp = getattr(jc, 'cparent', None)
    if cp is not None and len(cp):
        posR = -np.ones(N, np.int64); posR[R] = np.arange(len(R))
        pr = posR[cp.cpu().numpy()]; okc = pr >= 0
        if okc.any():
            chi = torch.as_tensor(np.nonzero(okc)[0] + jc.nfix, device=S.AUX); chs = torch.as_tensor(pr[okc], device=S.AUX)

    def delta(Fp):
        f = TF.grid_sample(Fp, coords, mode='bilinear', padding_mode='border', align_corners=True)
        return (f.view(3, -1).t() * gate_t / S.C0).clamp(-1.4, 1.4)          # ΔDC

    def scatter(d):
        Ds = torch.zeros((jc.N, 3), device=S.AUX).index_put((ist,), d)
        if chi is not None: Ds = Ds.index_put((chi,), d[chs])
        return Ds

    def pre_rgb(cc):                                       # 该相机下 SH 求值 + 0.5（未截断），与 gsplat 内部一致
        cp_ = torch.as_tensor(cc[:3, 3], dtype=torch.float32, device=S.AUX)
        out = torch.empty((jc.N, 3), dtype=torch.float32, device=S.AUX); B_ = 2000000
        with torch.no_grad():
            for s0 in range(0, jc.N, B_):
                out[s0:s0 + B_] = _shf(jc.sh, jc.means[s0:s0 + B_] - cp_, jc.col[s0:s0 + B_]) + .5
        return out

    def rast(rgb, cc):
        vm = torch.as_tensor(np.linalg.inv(cc), dtype=torch.float32, device=S.AUX)[None]
        kk = torch.as_tensor(KK, dtype=torch.float32, device=S.AUX)[None]
        o, _, _ = S.rasterization(jc.means, jc.quats, jc.scales, jc.op, rgb, vm, kk, int(KW), int(KH), sh_degree=None,
                                  near_plane=.01, far_plane=1e10, render_mode='RGB', rasterize_mode='antialiased')
        return o[0]

    VD = []
    for cam, cc, it in views:
        pre = pre_rgb(cc)
        with torch.no_grad():
            I0 = rast(pre.clamp_min(0.), cc)
            if not VD:
                ref, _ = jc.render(cc, KK, KW, KH)
                print('场：RGB 通路与 SH 通路渲染差 max %.2e' % float((ref - I0).abs().max()), flush=True)
                del ref
        Tt = I0 + torch.as_tensor(it['Df'], device=S.AUX)
        Um = torch.as_tensor(it['U'], device=S.AUX)
        VD.append((it['az'], cc, pre, I0, Tt, Um))
    ITS = int(os.environ.get('EXT_FITS', 200)); LR = float(os.environ.get('EXT_FLR', .05))
    LS = float(os.environ.get('EXT_FLS', .2)); L0 = float(os.environ.get('EXT_FL0', 0.))
    opt = torch.optim.Adam([F], lr=LR)

    def stats(Dd_):
        s = []
        with torch.no_grad():
            for az_, cc, pre, I0, Tt, Um in VD:
                I = rast((pre + S.C0 * Dd_).clamp_min(0.), cc)
                s.append('%+.0f:%.1f/%.1f' % (az_, float((I - Tt).abs()[Um].mean() * 255), float((I - I0).abs()[Um].mean() * 255)))
        return ' '.join(s)

    print('场 it  -   区内残差/区内改动  ' + stats(torch.zeros((jc.N, 3), device=S.AUX)), flush=True)
    for k in range(ITS):
        for g_ in opt.param_groups: g_['lr'] = LR * (.1 + .45 * (1 + math.cos(math.pi * k / ITS)))
        opt.zero_grad(set_to_none=True)
        Ds = scatter(delta(F))
        Dg = Ds.detach().requires_grad_(True)
        ld = 0.
        for az_, cc, pre, I0, Tt, Um in VD:
            I = rast((pre + S.C0 * Dg).clamp_min(0.), cc)
            l_ = ((I - Tt) ** 2).mean() / len(VD)
            l_.backward(); ld += float(l_)
        Ds.backward(Dg.grad)
        dx = F[..., 1:] - F[..., :-1]; dy = F[..., 1:, :] - F[..., :-1, :]; dz = F[:, :, 1:] - F[:, :, :-1]
        lreg = LS * ((dx ** 2).sum() + (dy ** 2).sum() + (dz ** 2).sum()) / occ + L0 * (F ** 2).sum() / occ
        lreg.backward()
        opt.step()
        if k % 30 == 29 or k == ITS - 1:
            print('场 it %3d  数据 %.3e 正则 %.3e  %s  %.0fs' % (k, ld, float(lreg), stats(Ds.detach()), time.time() - t_), flush=True)
        del Ds, Dg
    with torch.no_grad():
        dF = delta(F).detach()
    # 4) 细节层（EXT_FDET=1）：低频场冻结，再给每行一个自由 ΔDC r_i 去追全分辨率 2D 目标里的花纹。
    #    花纹在不同视角的 2D 编辑里位置各不相同，联合拟合只会互相糊掉 —— 所以每行只听一个视角：
    #    把它看得最清楚的那个（严格可见 × 掩码内 × 投影面积最大）。这就是多照片贴图里的"每面选最佳视角"，
    #    低频的全局一致交给上面的场（相当于接缝调平），视角交界处只剩花纹相位的接缝。
    if os.environ.get('EXT_FDET', '1') == '1':
        t2_ = time.time()
        n_ = len(R); sco = np.zeros((n_, len(views)), np.float32)
        for k_, (cam, cc, it) in enumerate(views):
            z = np.matmul(xyz[R] - cc[:3, 3], cc[:3, 2])
            ui_, qi_ = it['ui'][R], it['qi'][R]
            dd = it['Dd'][qi_, ui_]
            rel = np.where(dd > 0, (z - dd) / np.maximum(dd, 1e-6), np.inf)
            sv = it['inb'][R] & (rel > REL0) & (rel < REL1)
            Ub = S.ndimage.gaussian_filter(it['U'].astype(np.float32), 2.)[qi_, ui_]
            ar = np.zeros(n_, np.float32)
            if sv.any(): ar[sv] = foot_area(R[sv], cc)          # foot_area 按全云行号取几何（sc.cloud）
            sco[:, k_] = np.where(sv & (Ub > .5), np.log(np.clip(ar, 1e-3, 1e9)) + 50., 0.)
        own = np.where(sco.max(1) > 0, sco.argmax(1), -1)
        print('细节：每行最佳视角 %s（无主 %d 行）' % (
            ' '.join('%+.0f:%d' % (views[k_][2]['az'], int((own == k_).sum())) for k_ in range(len(views))), int((own < 0).sum())), flush=True)
        OWNM = [torch.as_tensor(own == k_, device=S.AUX)[:, None].float() for k_ in range(len(views))]
        r = torch.zeros((n_, 3), device=S.AUX, requires_grad=True)
        optr = torch.optim.Adam([r], lr=float(os.environ.get('EXT_FDLR', .015)), eps=1e-14)   # 逐行梯度 ~1e-9，默认 eps 会把它压没
        DITS = int(os.environ.get('EXT_FDITS', 200)); LR_ = float(os.environ.get('EXT_FDL2', 1e-4))
        CLD = float(os.environ.get('EXT_FCLAMP', 2.))          # 花纹（深红叶子）需要的 ΔDC 可能超过色调场的 ±1.4
        TF_ = []
        for (az_, cc, pre, I0, Tt, Um), (cam, _cc, it) in zip(VD, views):
            Tf = I0 + torch.as_tensor(it['tgt'].astype(np.float32) / 255. - it['cur'].astype(np.float32) / 255., device=S.AUX)
            TF_.append(Tf)
        for k in range(DITS):
            for g_ in optr.param_groups: g_['lr'] = float(os.environ.get('EXT_FDLR', .015)) * (.1 + .45 * (1 + math.cos(math.pi * k / DITS)))
            d_ = (dF + gate_t * r).clamp(-CLD, CLD)          # 花纹也只给归属可信的行（碎斑行 gate 小）
            Ds = scatter(d_.detach())
            gr = torch.zeros_like(r); ld = 0.
            for k_, (az_, cc, pre, I0, Tt, Um) in enumerate(VD):
                Dg = Ds.clone().requires_grad_(True)
                I = rast((pre + S.C0 * Dg).clamp_min(0.), cc)
                l_ = ((I - TF_[k_]) ** 2).sum() / 3.        # 求和而非平均：逐行梯度才在 1e-2 量级，L2 正则的相对权重才有意义
                l_.backward(); ld += float(l_)
                g_s = Dg.grad[ist]
                if chi is not None: g_s = g_s.index_add(0, chs, Dg.grad[chi])
                gr += g_s * OWNM[k_]
                del Dg, I, l_
            r.grad = gr * gate_t + 2 * LR_ * r.detach()
            optr.step()
            if os.environ.get('EXT_FDBG') == '1' and (k < 4 or k % 10 == 0):
                print('  dbg it%d |gr| mean %.3e max %.3e nz %.3f  |r| mean %.3e  ld %.4e' % (k, float(gr.abs().mean()), float(gr.abs().max()), float((gr != 0).float().mean()), float(r.detach().abs().mean()), ld), flush=True)
            if k % 30 == 29 or k == DITS - 1:
                print('细节 it %3d  数据 %.3e  %s  %.0fs' % (k, ld / len(VD) / (KW * KH), stats(scatter((dF + gate_t * r).clamp(-CLD, CLD)).detach()), time.time() - t2_), flush=True)
            del Ds, gr
        dF = (dF + gate_t * r.detach()).clamp(-CLD, CLD)
        del r, optr, TF_, OWNM
    dn = dF.cpu().numpy()
    use = (np.abs(dn) * S.C0 * 255).max(1) > .25
    np.savez_compressed(D / '场.npz', F=F.detach().cpu().numpy().astype(np.float16), lo=lo_g, h=np.array([h]),
                        rows=R.astype(np.int32), gate=gate.astype(np.float16))
    print('场：%d 行改色（|Δ|>0.25/255），%.0fs' % (int(use.sum()), time.time() - t_), flush=True)
    del VD, jc, F, opt, coords
    torch.cuda.empty_cache()
    return R[use], torch.as_tensor(dn[use], device=S.AUX)


if FIELD:
    rr_, dd_ = field_solve()
    np.savez_compressed(D / '延伸.npz', fmt=np.array([3]), rows=rr_.astype(np.int32), dc=dd_.cpu().numpy().astype(np.float16))
    ovr_final, n_ovr = [(rr_, dd_)], int(len(rr_))
    for lg_ in log:                                  # 每个视角：画面内被改色的行数
        if lg_.get('field'): lg_['rows'] = int(INFO[lg_['cam']]['inb'][rr_].sum())
elif ovr:
    R = np.concatenate([r for r, _ in ovr])
    C = torch.cat([d for _, d in ovr]).cpu().numpy().astype(np.float32)
    uq, inv = np.unique(R, return_inverse=True)
    Nq = len(uq); K_ = len(ovr)
    cam_list = OVC
    Dm_ = np.zeros((Nq, K_, 3), np.float32); Hm_ = np.zeros((Nq, K_), bool)
    off_ = 0
    for k_, (rk, dk) in enumerate(ovr):
        nk_ = len(rk); m_ = inv[off_:off_ + nk_]; off_ += nk_
        Dm_[m_, k_] = dk.detach().cpu().numpy(); Hm_[m_, k_] = True
    cnt_ = Hm_.sum(1).astype(np.float32)
    MODE = os.environ.get('EXT_MERGE', 'mean')
    if MODE == 'median':
        acc_ = np.zeros((Nq, 3), np.float32)
        for c_ in range(3):
            acc_[:, c_] = np.nanmedian(np.where(Hm_, Dm_[:, :, c_], np.nan), axis=1)
        print('合并：逐通道中位（多视角）', flush=True)
    elif MODE == 'wown':
        # 面积加权：一行在视角 v 的屏幕上覆盖 ~σ_v² 个像素，对 v 的画面误差的贡献也 ~σ_v²，
        # 所以各视角独立解按 σ^{2P} 加权融合 —— 谁把这行看得越近越大，谁说了算。
        # 独立 2D 编辑在重叠行上常方向相反（+180 想提亮、−140 想压暗），等权平均会把两者都抵消；
        # 面积加权让近的视角主导，抵消带消失、画面按视角自然过渡。
        P = float(os.environ.get('EXT_OWNP', 1.))
        QG = float(os.environ.get('EXT_OWNG', 2.))      # 逐行增益权重 g^QG：被遮挡、给多少都不动画面的行自解不可靠
        cc_of = {ck: _cc for _az, ck, _cc in picks}
        LW_ = np.full((Nq, K_), -np.inf, np.float32); off_ = 0
        for k_, (rk, dk) in enumerate(ovr):
            nk_ = len(rk); m_ = inv[off_:off_ + nk_]; off_ += nk_
            ck = cam_list[k_]
            if os.environ.get('EXT_OWNSIG') == '1':     # 旧权：主轴 σ²
                if ck not in SIGO:
                    idxk = KP[rk].astype(np.int64); okk = idxk >= 0
                    sg_ = np.zeros(len(rk), np.float32); sg_[okk] = foot_sig(rk[okk], cc_of[ck])
                    SIGO[ck] = np.clip(sg_, 1., 64.)
                lw_ = (2 * P) * np.log(np.maximum(SIGO[ck], 1.))
            else:
                # 该行在这个视角的画面误差里占的权重：投影椭圆面积（像素²）× 屏幕变化敏感度 g²。
                # 掠射视角主轴上被拉长但面积被压扁；被遮挡的行 g 小、自解靠放大 Δ 硬撑，权重低。
                # 权重在对数域算完再逐行 softmax，避免面积^P 溢出（近相机的高斯投影极大）。
                aa_ = foot_area(rk.astype(np.int64), cc_of[ck]) if ck not in SIGO else SIGO[ck]
                SIGO[ck] = aa_
                gv_ = GVO.get(ck, np.ones(len(rk), np.float32))
                lw_ = P * np.log(np.clip(aa_, 1., 1e9)) + QG * np.log(np.maximum(gv_, 1e-3))
            LW_[m_, k_] = lw_
        LWm_ = np.where(Hm_, LW_, -np.inf).max(1)
        Wt_ = np.exp(np.where(Hm_, LW_ - LWm_[:, None], -np.inf)).astype(np.float32)
        wsum_ = Wt_.sum(1)
        acc_ = (Dm_ * Wt_[..., None]).sum(1) / np.maximum(wsum_, 1e-12)[:, None]
        print('合并：面积×g 加权（面积^%g · g^%g%s；单视角 %d 行，多视角 %d 行）' % (P, QG, ' · σ²' if os.environ.get('EXT_OWNSIG') == '1' else '', int((cnt_ == 1).sum()), int((cnt_ > 1).sum())), flush=True)
        if os.environ.get('EXT_MDIAG') == '1':
            azs_ = [round(azel(cc_of[ck])[0], 0) for ck in OVC]
            for k_ in range(K_):
                m_ = np.nonzero(Hm_[:, k_])[0]
                sh_ = Wt_[m_, k_] / np.maximum(wsum_[m_], 1e-12)
                own_ = Dm_[m_, k_].mean(1); mg_ = acc_[m_].mean(1)
                mul_ = cnt_[m_] > 1
                print('  MDIAG az %+6.0f rows %7d  份额>0.5 %4.0f%%  单视角行均值 %+.2f  多视角(%d行) 自解 %.2f 融合 %.2f 份额均值 %.2f' % (
                    azs_[k_], len(m_), 100 * float((sh_ > .5).mean()), float(own_[~mul_].mean()) if (~mul_).any() else 0.,
                    int(mul_.sum()), float(own_[mul_].mean()) if mul_.any() else 0., float(mg_[mul_].mean()) if mul_.any() else 0.,
                    float(sh_[mul_].mean()) if mul_.any() else 0.), flush=True)
    elif MODE == 'cons':
        # 方向共识：重叠行里同向（cos>TAU）的视角聚成一簇，取最大的同向簇取均值；
        # 没有任何 2 个视角同向的行按 EXT_TIE（mean=均值 / zero=不改 / large=取最大）处理。
        # 典型冲突：+180 的高频柔光把墙提亮，而 −140/+140 都在压暖变暗 —— 取平均会在三者共见的
        # 天井带里把方向抵消，于是 −100 的画面里出现一条亮斑条。共识取占多数的方向。
        TAU = float(os.environ.get('EXT_TAU', .5)); TIE = os.environ.get('EXT_TIE', 'mean')
        acc_ = (Dm_ * Hm_[..., None]).sum(1) / np.maximum(cnt_, 1)[:, None]
        multi = np.nonzero(cnt_ > 1)[0]
        for m_ in (2, 3, 4, 5):
            sel = multi[cnt_[multi] == m_]
            if not len(sel): continue
            cols = np.nonzero(Hm_[sel])[1].reshape(len(sel), m_)
            sub = np.take_along_axis(Dm_[sel], cols[:, :, None], 1)
            ln = np.linalg.norm(sub, axis=2)
            u_ = sub / np.maximum(ln, 1e-6)[..., None]
            cos = np.einsum('nic,njc->nij', u_, u_)
            cl = ((cos > TAU) | np.eye(m_, dtype=bool)[None]).astype(np.float32)
            sz = cl.sum(2)
            i0 = np.argmax(sz + 1e-3 * ln, 1)             # 平票时取含最大 |Δ| 视角的簇
            w_ = cl[np.arange(len(sel)), i0]
            Fc = (sub * w_[..., None]).sum(1) / np.maximum(w_.sum(1), 1)[:, None]
            has = sz.max(1) >= 2
            acc_[sel[has]] = Fc[has]
            if TIE == 'zero':
                acc_[sel[~has]] = 0
            elif TIE == 'large':
                pick = np.argmax(ln, 1); acc_[sel[~has]] = sub[~has, pick[~has]]
            else:
                acc_[sel[~has]] = sub[~has].mean(1)
        print('合并：方向共识 tau %.2f tie=%s（多视角 %d 行）' % (TAU, TIE, int((cnt_ > 1).sum())), flush=True)
    else:
        # 每个视角都是独立解出来的完整 Δ，重叠的行取平均当折中；相加会过冲（+140 改动 12.7→18.4）。
        acc_ = np.zeros((Nq, 3), np.float32); cw_ = np.zeros(Nq, np.float32)
        np.add.at(acc_, inv, C); np.add.at(cw_, inv, 1)
        acc_ = acc_ / np.maximum(cw_, 1)[:, None]
    acc_ = np.clip(acc_, -1.4, 1.4)
    # 三维体素扩散：同一块墙上有大块补洞点和它旁边的细点，各自在屏幕中心采到的残差不一样，
    # 大点就会在画面上糊出一条和邻居对不上的色带（+80 中间那抹橙）；不同视角各解各的，
    # 在可见性边界（重叠区 ↔ 单视角区）两侧幅度也对不上，画面里留下直边。按 10 cm 体素把 Δ 和
    # 邻居反复拉齐（EXT_VOXITER 轮），颜色在三维里连续了，斑驳和接缝就化开成渐变。
    VC = float(os.environ.get('EXT_VOX', .10)); VW = float(os.environ.get('EXT_VOXW', .6))
    VI = int(os.environ.get('EXT_VOXITER', 1))
    if VC > 0 and VI > 0:
        P = np.asarray(sc.cloud.xyz[uq], np.float32)
        kk_ = np.floor(P / VC).astype(np.int64)
        key = (kk_[:, 0] + 4096) * 16777216 + (kk_[:, 1] + 4096) * 4096 + (kk_[:, 2] + 4096)
        uk_, inv_ = np.unique(key, return_inverse=True)      # np.unique 返回已排序的键
        mo_ = (-1, 0, 1); offs_ = [dx * 16777216 + dy * 4096 + dz for dx in mo_ for dy in mo_ for dz in mo_]
        for it_ in range(VI):
            vs = np.zeros((len(uk_), 3), np.float32); vc = np.zeros(len(uk_), np.float32)
            np.add.at(vs, inv_, acc_); np.add.at(vc, inv_, 1)
            vs /= np.maximum(vc, 1)[:, None]
            tot = np.zeros((len(uk_), 3), np.float32); num = np.zeros(len(uk_), np.float32)
            BT = float(os.environ.get('EXT_VOXB', 0.))       # 值域双边：只和颜色相近的邻居拉齐（0=关，纯空间扩散）
            for o_ in offs_:
                kq = uk_ + o_
                j = np.searchsorted(uk_, kq)
                ok = (j < len(uk_)); jj = np.where(ok, j, 0)
                ok &= uk_[jj] == kq
                if BT > 0:
                    d2 = ((vs[jj[ok]] - vs[ok]) ** 2).sum(1)
                    bw = np.exp(-d2 / (2 * BT * BT))
                    tot[ok] += vs[jj[ok]] * bw[:, None]; num[ok] += bw
                else:
                    tot[ok] += vs[jj[ok]]; num[ok] += 1
            vm = tot / np.maximum(num, 1)[:, None]
            acc_ = np.clip((1 - VW) * acc_ + VW * vm[inv_], -1.4, 1.4)
        print('体素平滑 %.0f cm ×%d：每轮卷入邻居权重 %.0f%%' % (VC * 100, VI, VW * 100), flush=True)
    # fmt=3: dc 存的是 ΔDC（增量），渲染时父行与细节子点一起加，见 build_state
    np.savez_compressed(D / '延伸.npz', fmt=np.array([3]),
                        rows=uq.astype(np.int32), dc=acc_.astype(np.float16))
    ovr_final = [(uq, torch.as_tensor(acc_, device=S.AUX))]
    n_ovr = int(len(uq))
else:
    ovr_final, n_ovr = [], 0
S.save_state(D / '颜色.npz', base, jid)
(D / '作业.json').write_text(json.dumps(dict(id=oid, scene=name, base=jid, text=meta.get('text'), prompt=PROMPT,
                                             found=FOUND, status='done', stage='延伸', views=log, rows=n_ovr),
                                        ensure_ascii=False, indent=1))
print('override saved, %.0fs' % (time.time() - t0), flush=True)

# ---- 对照：关 / 开 / 全景真值；并量锚点被动了多少 ----
pano = np.asarray(Image.open(Path(S.SCENES[name]['world']) / 'scene/panorama.png').convert('RGB'), 'f4') / 255.
PH, PW = pano.shape[:2]; pano_t = torch.as_tensor(pano, device=S.AUX)


def gt_for(c2w, k, w, h):
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    uu, vv = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
    d = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    dw = np.matmul(d, c2w[:3, :3].astype(np.float64).T)
    lon = np.arctan2(np.matmul(dw, right), np.matmul(dw, fwd)) + math.pi
    lat = np.arcsin(np.clip(np.matmul(dw, up), -1, 1))
    xs = (np.mod(lon, 2 * np.pi) / (2 * np.pi)) * PW - .5
    ys = ((np.pi / 2 - lat) / np.pi) * PH - .5
    x0 = np.floor(xs).astype(np.int64); y0 = np.floor(ys).astype(np.int64)
    ax = torch.as_tensor((xs - x0).astype(np.float32), device=S.AUX)[..., None]
    ay = torch.as_tensor((ys - y0).astype(np.float32), device=S.AUX)[..., None]
    xm0 = np.mod(x0, PW); xm1 = np.mod(x0 + 1, PW); y0c = np.clip(y0, 0, PH - 1); y1c = np.clip(y0 + 1, 0, PH - 1)
    return pano_t[y0c, xm0] * (1 - ax) * (1 - ay) + pano_t[y0c, xm1] * ax * (1 - ay) + pano_t[y1c, xm0] * (1 - ax) * ay + pano_t[y1c, xm1] * ax * ay


with torch.inference_mode():
    st = build_state(base, []); ao = S.u8(st.render(sc.c0, sc.k0, KW, KH)[0]); drop_state(st)
    st = build_state(base, ovr_final); an = S.u8(st.render(sc.c0, sc.k0, KW, KH)[0]); drop_state(st)
    torch.cuda.empty_cache()
anchor_d = float(np.abs(an.astype(np.int16) - ao.astype(np.int16)).mean())
print('anchor mean |Δ| %.4f/255' % anchor_d, flush=True)
if os.environ.get('EXT_DBG') == '1':
    S.save_jpg(ao, D / '锚点_关.jpg', 92); S.save_jpg(an, D / '锚点_开.jpg', 92)

rows_out = []
for az, cam, cc in picks:
    it = INFO[cam]
    if it.get('skip'):
        rows_out.append(dict(az=it['az'], cam=cam, skipped=True)); continue
    with torch.inference_mode():
        st = build_state(base, []); off = S.u8(st.render(cc, KK, KW, KH)[0]); drop_state(st)
        st = build_state(base, ovr_final); on = S.u8(st.render(cc, KK, KW, KH)[0]); drop_state(st)
    g = gt_for(cc, KK, KW, KH).cpu().numpy()
    S.save_jpg(off, D / ('侧_%+05d_关.jpg' % int(round(it['az']))), 92)
    S.save_jpg(on, D / ('侧_%+05d_开.jpg' % int(round(it['az']))), 92)
    S.save_jpg((np.clip(g, 0, 1) * 255 + .5).astype(np.uint8), D / ('侧_%+05d_GT.jpg' % int(round(it['az']))), 92)
    m = np.ones((KH, KW), bool); m[:8] = m[-8:] = False; m[:, :8] = m[:, -8:] = False
    ps = lambda im: 10 * math.log10(1 / max(float(((im.astype(np.float32) / 255. - g)[m] ** 2).mean()), 1e-12))
    tgt = it['tgt'].astype(np.float32) / 255.
    dts = float(np.abs(on.astype(np.float32) / 255. - tgt)[m].mean() * 255)
    tlp = S.ndimage.gaussian_filter(tgt, (6, 6, 0))          # 三维点密度能承载的低频，才是公平目标
    dlp = float(np.abs(on.astype(np.float32) / 255. - tlp)[m].mean() * 255)
    lg = [x for x in log if x['cam'] == cam][0]
    UM = it['U'].copy(); UM[:8] = UM[-8:] = False; UM[:, :8] = UM[:, -8:] = False
    onf = on.astype(np.float32) / 255.; offf = off.astype(np.float32) / 255.
    chg = onf - offf
    ex_ = {}
    if 'Df' in it:                                            # 改进后：与平滑色调场的差 / 改动场高频（斑驳度）/ 区外渗色
        d_tone = float(np.abs(onf - np.clip(offf + it['Df'], 0, 1))[UM].mean() * 255)
        hp = chg - S.ndimage.gaussian_filter(chg, (12, 12, 0))
        mot = float(np.abs(hp)[UM].mean() * 255)
        chg_out = float(np.abs(chg)[~it['U']].mean() * 255)
        if os.environ.get('EXT_OWN') == '1' and cam in OWN:   # 诊断：只开这个视角自己的解（合并前的上限）
            with torch.inference_mode():
                st = build_state(base, [OWN[cam]]); ono = S.u8(st.render(cc, KK, KW, KH)[0]); drop_state(st)
            S.save_jpg(ono, D / ('侧_%+05d_独.jpg' % int(round(it['az']))), 92)
            onof = ono.astype(np.float32) / 255.; chgo = onof - offf
            ex_['d_tone_own'] = round(float(np.abs(onof - np.clip(offf + it['Df'], 0, 1))[UM].mean() * 255), 2)
            ex_['mot_own'] = round(float(np.abs(chgo - S.ndimage.gaussian_filter(chgo, (12, 12, 0)))[UM].mean() * 255), 2)
            ex_['chg_out_own'] = round(float(np.abs(chgo)[~it['U']].mean() * 255), 2)
            ex_['dE_m_own'] = round(float(np.abs(ono.astype(np.int16) - off.astype(np.int16))[UM].mean()), 2)
            print('  OWN az %+6.1f 色调差 %.2f 高频 %.2f 区外 %.2f 区内改动 %.2f' % (
                it['az'], ex_['d_tone_own'], ex_['mot_own'], ex_['chg_out_own'], ex_['dE_m_own']), flush=True)
    else:
        d_tone = mot = chg_out = None
    lg = dict(lg, anchor_d=round(anchor_d, 4), d_to_target=round(dts, 2), d_lp=round(dlp, 2),
              dE=round(float(np.abs(on.astype(np.int16) - off.astype(np.int16)).mean()), 2),
              dE_m=round(float(np.abs(on.astype(np.int16) - off.astype(np.int16))[UM].mean()), 2),
              dt_m=round(float(np.abs(on.astype(np.float32) / 255. - tlp)[UM].mean() * 255), 2),
              dt0_m=round(float(np.abs(off.astype(np.float32) / 255. - tlp)[UM].mean() * 255), 2),
              d_tone=None if d_tone is None else round(d_tone, 2), mot=None if mot is None else round(mot, 2),
              chg_out=None if chg_out is None else round(chg_out, 2), **ex_)
    rows_out.append(lg)
    print('az %+6.1f  改动 %.2f/255  与目标差 %.2f/255  色调差 %s  高频 %s  区外 %s' % (
        lg['az'], lg['dE'], lg['d_to_target'], lg['d_tone'], lg['mot'], lg['chg_out']), flush=True)

(D / '延伸_对比.json').write_text(json.dumps(rows_out, ensure_ascii=False, indent=1))
print('ALL DONE %.0fs' % (time.time() - t0), flush=True)
