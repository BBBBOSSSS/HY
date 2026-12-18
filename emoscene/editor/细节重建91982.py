# -*- coding: utf-8 -*-
"""v19 原型：零空间细节重建。

只动"主视角（锚点）看不见"的高斯：把它们细分到约 1 个全景像素，颜色从 54 个全景视角带深度遮挡窗烘进去，
其他高斯一律不动；然后逐像素校验正面渲染不变。评测：54 个全景相机上渲染 vs 全景原像素的 PSNR/清晰度。

usage: 细节重建91982.py <scene> <out_dir> [target_px]
"""
import sys, os, json, math, time
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
import 服务91982 as S
from common91942 import quat2mat

name, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
TGT = float(sys.argv[3]) if len(sys.argv) > 3 else .7      # 子点在全景中心看到的 sigma（主视角像素）
T0 = time.time()
def log(*a): print('%6.1fs' % (time.time() - T0), *a, flush=True)

sc = S.Scene(name)
cl = sc.cloud
X = cl.xyz.astype(np.float64)
N0 = cl.N
cfg = S.SCENES[name]
pano = np.asarray(Image.open(Path(cfg['world']) / 'scene/panorama.png').convert('RGB'), 'f4') / 255.
PH, PW = pano.shape[:2]
pano_t = torch.as_tensor(pano, device=S.AUX)
up = -sc.c0[:3, 1].astype(np.float64); fwd = sc.c0[:3, 2].astype(np.float64); right = sc.c0[:3, 0].astype(np.float64)
pn = sorted(n for n in sc.cams if n.startswith('panorama_'))
log('scene %s rows %d pano %dx%d cams %d' % (name, N0, PW, PH, len(pn)))


def gt_for(c2w, k, w, h, lon0, sgn=1.0):
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    uu, vv = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
    d = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    dw = d @ c2w[:3, :3].astype(np.float64).T
    lon = np.arctan2(dw @ right, dw @ fwd) * sgn + lon0
    lat = np.arcsin(np.clip(dw @ up, -1, 1))
    xs = (np.mod(lon, 2 * np.pi) / (2 * np.pi)) * PW - .5
    ys = ((np.pi / 2 - lat) / np.pi) * PH - .5
    x0 = np.floor(xs).astype(np.int64); y0 = np.floor(ys).astype(np.int64)
    ax = torch.as_tensor((xs - x0).astype(np.float32), device=S.AUX)[..., None]
    ay = torch.as_tensor((ys - y0).astype(np.float32), device=S.AUX)[..., None]
    xm0 = np.mod(x0, PW); xm1 = np.mod(x0 + 1, PW); y0c = np.clip(y0, 0, PH - 1); y1c = np.clip(y0 + 1, 0, PH - 1)
    c00, c10, c01, c11 = pano_t[y0c, xm0], pano_t[y0c, xm1], pano_t[y1c, xm0], pano_t[y1c, xm1]
    return c00 * (1 - ax) * (1 - ay) + c10 * ax * (1 - ay) + c01 * (1 - ax) * ay + c11 * ax * ay


CAMS = []
for nm in pn:
    c2w, k = sc.pose(nm); CAMS.append((nm, c2w, k, int(2 * k[0, 2]), int(2 * k[1, 2])))

# 全景经度原点：A0000 的 GT 与锚点渲染对齐
c2w0, k0 = sc.pose(pn[0]); W_, H_ = int(2 * k0[0, 2]), int(2 * k0[1, 2])
with torch.inference_mode():
    r0 = cl.render(c2w0, k0, W_, H_)[0][..., :3].clamp(0, 1).cpu().numpy()
best = None
for sgn in (1., -1.):
    for deg in range(0, 360, 2):
        with torch.inference_mode():
            g = gt_for(c2w0, k0, W_, H_, math.radians(deg), sgn).cpu().numpy()
        e = float(np.abs(g[40:-40, 40:-40] - r0[40:-40, 40:-40]).mean())
        if best is None or e < best[0]: best = (e, sgn, deg)
SGN, LON0 = best[1], math.radians(best[2]); log('calibrate', best)

# 锚点权重：恰为 0 的行才是零空间
colg = torch.zeros_like(cl.col).requires_grad_(True)
with torch.inference_mode(False):
    cl.render(sc.c0, sc.k0, S.W0, S.H0, colors=colg)[0].sum().backward()
w0 = colg.grad[:, 0, :].abs().sum(-1).detach().cpu().numpy()
null = w0 <= 0
log('null rows %d of %d (%.1f%%)' % (null.sum(), N0, 100 * null.mean()))

# 从全景中心看，每个零空间行横跨多少像素（屏幕平面长轴）
def screen_sigma(idx, seed=0):
    q = cl.quats[torch.as_tensor(idx, device=S.AUX)].cpu().numpy().astype(np.float64); q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    Rm = quat2mat(q); s_ = cl.scl[idx].astype(np.float64)
    Sg = np.einsum('mij,mj,mkj->mik', Rm, s_ * s_, Rm)
    rv = X[idx] - sc.c0[:3, 3]; dd = np.maximum(np.linalg.norm(rv, axis=1), 1e-12); rh = rv / dd[:, None]
    a_ = np.cross(rh, up); a_ /= np.maximum(np.linalg.norm(a_, axis=1, keepdims=True), 1e-12); b_ = np.cross(rh, a_)
    qa = np.einsum('mi,mij,mj->m', a_, Sg, a_); qb = np.einsum('mi,mij,mj->m', a_, Sg, b_); qc = np.einsum('mi,mij,mj->m', b_, Sg, b_)
    lam = .5 * (qa + qc) + np.sqrt(np.maximum(.25 * (qa - qc) ** 2 + qb * qb, 0))
    return np.sqrt(np.maximum(lam, 0)) / dd * sc.k0[0, 0]

sel = np.nonzero(null)[0]
PROT = os.environ.get('PROTECT')          # 已编辑父行的 npz：这些行由编辑算子自己细分，重建层不许碰
if PROT:
    pr = np.unique(np.load(PROT)['rows'].astype(np.int64))
    keep_ = ~np.isin(sel, pr)
    log('protect %d edited rows -> %d candidates excluded' % (len(pr), int((~keep_).sum())))
    sel = sel[keep_]
sig = screen_sigma(sel)
use = sel[sig > TGT * .75]
log('subdivide candidates %d (sigma q10/50/90 %.2f/%.2f/%.2f px)' % (len(use), *np.percentile(sig, [10, 50, 90])))

# 屏幕平面内的网格细分（近似 v17 的 ray 帧：沿视线方向的厚度保留在协方差里）
sig_use = screen_sigma(use)
k_ = np.clip(np.ceil(sig_use / TGT), 1, 6).astype(int)
BUDGET = int(float(os.environ.get('BUDGET', '6e7')))          # 子点预算，超了就整体放宽目标像素
while int((k_ * k_).sum()) > BUDGET:
    TGT *= 1.2; k_ = np.clip(np.ceil(sig_use / TGT), 1, 6).astype(int)
log('children budget %d -> expect %d (tgt %.2f px)' % (BUDGET, int((k_ * k_).sum()), TGT))
qm = cl.quats[torch.as_tensor(use, device=S.AUX)].cpu().numpy().astype(np.float64); qm /= np.maximum(np.linalg.norm(qm, axis=1, keepdims=True), 1e-12)
Rm = quat2mat(qm); s_ = cl.scl[use].astype(np.float64)
Sig = np.einsum('mij,mj,mkj->mik', Rm, s_ * s_, Rm)
rv = X[use] - sc.c0[:3, 3]; dd = np.maximum(np.linalg.norm(rv, axis=1), 1e-12); rh = rv / dd[:, None]
e1 = np.cross(rh, up); e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12); e2 = np.cross(rh, e1)
l1 = np.maximum(np.einsum('mi,mij,mj->m', e1, Sig, e1), 1e-16); l2 = np.maximum(np.einsum('mi,mij,mj->m', e2, Sig, e2), 1e-16)
op = cl.op[torch.as_tensor(use, device=S.AUX)].cpu().numpy().astype(np.float64)
CM, CS, CQ, CO, CP = [], [], [], [], []
E = np.stack([e1, e2, rh], -1)
for kk in np.unique(k_):
    m = k_ == kk
    idx = np.nonzero(m)[0]; K = kk * kk
    g = np.arange(kk) - (kk - 1) / 2.
    o0, o1 = np.meshgrid(g, g, indexing='ij'); o0 = o0.reshape(-1); o1 = o1.reshape(-1)
    sigf = float(os.environ.get('SIGF', '1.2'))
    s1 = np.sqrt(l1[idx]); s2 = np.sqrt(l2[idx]); c1 = sigf * s1 / kk; c2 = sigf * s2 / kk
    if kk == 1:
        a1 = np.zeros_like(s1); a2 = np.zeros_like(s2)
    else:
        a1 = np.sqrt(np.maximum(s1 ** 2 - c1 ** 2, 0) * 12 / (kk * kk - 1)); a2 = np.sqrt(np.maximum(s2 ** 2 - c2 ** 2, 0) * 12 / (kk * kk - 1))
    pm = X[use[idx]][:, None, :] + (o0[None, :, None] * a1[:, None, None]) * E[idx][:, None, :, 0] + (o1[None, :, None] * a2[:, None, None]) * E[idx][:, None, :, 1]
    Em = np.broadcast_to(E[idx][:, None], (len(idx), K, 3, 3))
    # 子点协方差：屏幕平面两轴收缩、沿视线不变
    Sc = np.zeros((len(idx), K, 3, 3))
    P2 = Em[:, :, :, :2] * np.stack([np.full((len(idx), K), c1[:, None]), np.full((len(idx), K), c2[:, None])], -1)[..., None, :]
    Sc = np.einsum('mkia,mkja->mkij', P2, P2)
    th = np.maximum(np.einsum('mi,mij,mj->m', rh[idx], Sig[idx], rh[idx]), 1e-16)
    Sc += (th[:, None, None, None] * rh[idx][:, None, :, None] * rh[idx][:, None, None, :])
    ev, Vc = np.linalg.eigh(Sc); Vc[:, :, :, 2] *= np.sign(np.linalg.det(Vc))[:, :, None]
    m_ = Vc
    t0 = np.stack([1 + m_[..., 0, 0] + m_[..., 1, 1] + m_[..., 2, 2], 1 + m_[..., 0, 0] - m_[..., 1, 1] - m_[..., 2, 2],
                   1 - m_[..., 0, 0] + m_[..., 1, 1] - m_[..., 2, 2], 1 - m_[..., 0, 0] - m_[..., 1, 1] + m_[..., 2, 2]], -1)
    ii = t0.argmax(-1); dn = 2 * np.sqrt(np.maximum(np.take_along_axis(t0, ii[..., None], -1)[..., 0], 1e-20))
    qq = np.zeros(m_.shape[:-2] + (4,))
    for c_ in range(4):
        qq[..., c_] = np.take_along_axis(np.stack([m_[..., 2, 1] - m_[..., 1, 2], m_[..., 0, 2] - m_[..., 2, 0], m_[..., 1, 0] - m_[..., 0, 1]], -1), (ii == c_)[..., None].astype(np.int64) * 0 + 0, -1)[..., 0] * 0
    # 直接用四元数公式的向量化版
    q = np.zeros(m_.shape[:-2] + (4,))
    for c_ in range(4):
        sel_ = ii == c_
        if not sel_.any(): continue
        mm = m_[sel_]
        if c_ == 0: v = np.stack([dn[sel_] / 4, (mm[:, 2, 1] - mm[:, 1, 2]) / dn[sel_], (mm[:, 0, 2] - mm[:, 2, 0]) / dn[sel_], (mm[:, 1, 0] - mm[:, 0, 1]) / dn[sel_]], 1)
        elif c_ == 1: v = np.stack([(mm[:, 2, 1] - mm[:, 1, 2]) / dn[sel_], dn[sel_] / 4, (mm[:, 0, 1] + mm[:, 1, 0]) / dn[sel_], (mm[:, 0, 2] + mm[:, 2, 0]) / dn[sel_]], 1)
        elif c_ == 2: v = np.stack([(mm[:, 0, 2] - mm[:, 2, 0]) / dn[sel_], (mm[:, 0, 1] + mm[:, 1, 0]) / dn[sel_], dn[sel_] / 4, (mm[:, 1, 2] + mm[:, 2, 1]) / dn[sel_]], 1)
        else: v = np.stack([(mm[:, 1, 0] - mm[:, 0, 1]) / dn[sel_], (mm[:, 0, 2] + mm[:, 2, 0]) / dn[sel_], (mm[:, 1, 2] + mm[:, 2, 1]) / dn[sel_], dn[sel_] / 4], 1)
        q[sel_] = v[:, [1, 2, 3, 0]]     # wxyz -> xyzw
    qf = q.reshape(-1, 4); Vf = Vc.reshape(-1, 3, 3)
    if np.abs(quat2mat(qf[:16]) - Vf[:16]).max() > 5e-3:      # 约定不对就换回来
        q = q[..., [3, 0, 1, 2]]
    CM.append(pm.reshape(-1, 3)); CS.append(np.sqrt(np.maximum(ev, 1e-16)).reshape(-1, 3))
    CQ.append(q.reshape(-1, 4)); CO.append(np.repeat(np.clip(op[idx] * float(os.environ.get('OPK', '.7')), 1e-4, .999), K, 0)); CP.append(np.repeat(idx, K))
CM = np.concatenate(CM); CS = np.concatenate(CS); CQ = np.concatenate(CQ); CO = np.concatenate(CO); CP = np.concatenate(CP)
log('children %d (parents %d)' % (len(CM), len(use)))

# ---------------------------------------------------------------- 烘颜色：逐全景视角投影，带深度遮挡窗
FILL = float(os.environ.get('FILL', '0'))
keep = np.ones(N0, bool)
if FILL <= 0: keep[use] = False          # 默认：父行被替换
else: log('FILL %.2f: parents kept as translucent underlay' % FILL)
base_col = cl.col.cpu().numpy()[keep]
cols = np.zeros((len(CM), 3)); wsum = np.zeros(len(CM))
BEST = os.environ.get('BAKE', 'avg') == 'best'
DLO, DHI = [float(v) for v in os.environ.get('DEPTH', '-.25,.06').split(',')]
bcol = np.zeros((len(CM), 3)); bscore = np.full(len(CM), -1e9)
for nm, c2w, k, w, h in CAMS[1:]:
    with torch.inference_mode():
        o = cl.render(c2w, k, w, h, depth=True)[0]
        D = o[..., 3].cpu().numpy()
        g = gt_for(c2w, k, w, h, LON0, SGN).cpu().numpy()
    Rcw = c2w[:3, :3].astype(np.float64); tc = c2w[:3, 3]
    v = (CM - tc) @ Rcw; z = v[:, 2]; zz = np.maximum(z, 1e-6)
    u = v[:, 0] / zz * k[0, 0] + k[0, 2]; qq = v[:, 1] / zz * k[1, 1] + k[1, 2]
    ui = np.floor(u).astype(int); qi = np.floor(qq).astype(int)
    ok = (z > .02) & (ui >= 0) & (ui < w) & (qi >= 0) & (qi < h)
    if not ok.any(): continue
    ok2 = np.zeros_like(ok); ok2[ok] = True
    rel = np.full(len(CM), np.inf); rel[ok] = (z[ok] - D[qi[ok], ui[ok]]) / np.maximum(D[qi[ok], ui[ok]], 1e-6)
    ok &= (rel >= DLO) & (rel <= DHI)
    cols[ok] += g[qi[ok], ui[ok]]; wsum[ok] += 1
    if BEST:
        sc_ = -np.abs(rel) - .001 * (np.hypot(u - k[0, 2], qq - k[1, 2]) / k[0, 0])
        bt = ok & (sc_ > bscore)
        if bt.any():
            bcol[bt] = g[qi[bt], ui[bt]]; bscore[bt] = sc_[bt]
log('baked: %.1f%% children hit >=1 view, mean views %.2f' % (100 * (wsum > 0).mean(), wsum.mean()))
par_col = cl.col.cpu().numpy()[use][CP][:, 0, :]
C0 = .28209479177387814
if BEST:
    child_col = np.where((bscore > -1e8)[:, None], (bcol - .5) / C0, par_col)
    log('bake=best depth[%.2f,%.2f] hit %.1f%%' % (DLO, DHI, 100 * (bscore > -1e8).mean()))
else:
    child_col = np.where((wsum > 0)[:, None], (cols / np.maximum(wsum, 1)[:, None] - .5) / C0, par_col)
KSH = cl.col.shape[1]
child_col4 = cl.col.cpu().numpy()[use][CP].copy()          # 先继承父点全部 SH（保留视角相关细节）
child_col4[:, 0, :] = child_col                              # DC 换成烘出来的漫反射
if os.environ.get('ABL') == 'geo':      # 只改几何：SH 原样
    log('ABL geo: children copy parent SH')


class C2:
    pass


def make_cloud(means, quats, scales, op_, col):
    c = object.__new__(S.Cloud)
    t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=S.AUX)
    c.means = t(means); c.quats = t(quats); c.scales = t(scales); c.op = t(op_); c.col = t(col); c.sh = int(round(math.sqrt(col.shape[1]))) - 1; c.N = len(means)
    return c


means2 = np.concatenate([cl.xyz[keep], CM]); quats2 = np.concatenate([cl.quats.cpu().numpy()[keep], CQ])
scales2 = np.concatenate([cl.scl[keep], CS]); op2 = np.concatenate([cl.op.cpu().numpy()[keep], CO])
if FILL > 0:        # 父行留在下面当"填充层"，压暗后只用它补洞
    op2[np.nonzero(keep)[0][use]] *= FILL
col2 = np.concatenate([base_col, child_col4], 0)
c2 = make_cloud(means2, quats2, scales2, op2, col2)
NB, NC = len(base_col), len(CM)
log('rebuilt cloud %d rows (base %d children %d)' % (c2.N, NB, NC))

# 锚点逐像素校验：仍有锚点权重的子点连同父行退回原样
colg2 = torch.zeros_like(c2.col).requires_grad_(True)
with torch.inference_mode(False):
    c2.render(sc.c0, sc.k0, S.W0, S.H0, colors=colg2)[0].sum().backward()
wc = colg2.grad[:, 0, :].abs().sum(-1).detach().cpu().numpy()
bad_child = wc[NB:] > 0
if bad_child.any():
    log('children touching the anchor frame: %d -> revert their parents' % bad_child.sum())
    badp = np.unique(CP[bad_child])
    # 把这些父行从细分里拿掉：重建（简单做法：children 颜色退回父色不够，几何也变了；所以整条重来一次）
    keep2 = keep.copy(); keep2[use[badp]] = True
    child_mask = np.ones(len(CM), bool); child_mask[np.isin(CP, badp)] = False
    CP = CP[child_mask]
    means2 = np.concatenate([cl.xyz[keep2], CM[child_mask]]); quats2 = np.concatenate([cl.quats.cpu().numpy()[keep2], CQ[child_mask]])
    scales2 = np.concatenate([cl.scl[keep2], CS[child_mask]]); op2 = np.concatenate([cl.op.cpu().numpy()[keep2], CO[child_mask]])
    col2 = np.concatenate([cl.col.cpu().numpy()[keep2], child_col4[child_mask]], 0)
    c2 = make_cloud(means2, quats2, scales2, op2, col2)
    NB, NC = int(keep2.sum()), int(child_mask.sum())
    log('rebuilt %d rows after revert (base %d children %d)' % (c2.N, NB, NC))
OPT = int(os.environ.get('OPT', '0'))
if OPT > 0:      # 多视角重拟合：只动子点颜色，基行（锚点可见的）冻结
    base_sh = c2.col[:NB].detach()
    child_sh = torch.nn.Parameter(c2.col[NB:].clone())
    init_sh = c2.col[NB:].detach().clone(); LAM = float(os.environ.get('LAM', '.5'))
    optm = torch.optim.Adam([child_sh], lr=float(os.environ.get('OPTLR', '.05')))
    rng = np.random.default_rng(0); vids = list(range(1, len(CAMS)))
    for it in range(OPT):
        colp = torch.cat([base_sh, child_sh], 0)
        sel = rng.choice(vids, 4, replace=False); loss = 0.
        for si in sel:
            nm, c2w, k, w, h = CAMS[si]
            o = c2.render(c2w, k, w, h, colors=colp)[0][..., :3]
            g = gt_for(c2w, k, w, h, LON0, SGN)
            loss = loss + (o - g).abs().mean()
        loss = loss / len(sel) + LAM * ((child_sh - init_sh) ** 2).mean()
        optm.zero_grad(); loss.backward(); optm.step()
        with torch.no_grad(): child_sh.clamp_(-.5 / C0, .5 / C0)
        if it % 10 == 0 or it == OPT - 1: log('opt %d/%d loss %.4f' % (it + 1, OPT, float(loss)))
    c2.col = torch.cat([base_sh, child_sh.detach()], 0)

with torch.inference_mode():
    a0 = cl.render(sc.c0, sc.k0, S.W0, S.H0)[0][..., :3].clamp(0, 1)
    a1 = c2.render(sc.c0, sc.k0, S.W0, S.H0)[0][..., :3].clamp(0, 1)
    dmax = float((a0 - a1).abs().max() * 255)
log('anchor pixel diff max %.4f/255' % dmax)

# ---------------------------------------------------------------- 评测
def hf_grey(rgb, m):
    g = rgb[..., 0] * .299 + rgb[..., 1] * .587 + rgb[..., 2] * .114
    lp = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(np.abs(lp[m[1:-1, 1:-1]]).mean() * 255)

def azel(cc):
    f = cc[:3, 2].astype(np.float64)
    return (math.degrees(math.atan2(float(np.dot(f, right)), float(np.dot(f, fwd)))),
            math.degrees(math.asin(max(-1., min(1., float(np.dot(f, up)))))))
# 留出相机：绕场景的"上"轴转半步，正好夹在两个烘色相机中间。
# （12-15 修正：之前绕世界 y 轴转 3.333 度，y 不是上轴，实际只是俯仰；方位也曾按文件名序号算，分带是错的。）
_el = [abs(azel(c[1])[1]) for c in CAMS]; _ring = sum(1 for e in _el if e <= min(_el) + 1.)
EVAL_ROT = math.radians(float(os.environ.get('EVAL_ROT', 180. / max(_ring, 1))))
def rot_up(c2w, th):
    v = up / np.linalg.norm(up)
    Kx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * np.array(np.matmul(Kx, Kx))
    o = c2w.copy(); o[:3, :3] = np.matmul(R, c2w[:3, :3].astype(np.float64)).astype(c2w.dtype); return o
rows = []
for nm, c2w0, k, w, h in CAMS:
    c2w = rot_up(c2w0, EVAL_ROT)
    with torch.inference_mode():
        b = cl.render(c2w, k, w, h)[0][..., :3].clamp(0, 1).cpu().numpy()
        a = c2.render(c2w, k, w, h)[0][..., :3].clamp(0, 1).cpu().numpy()
        g = gt_for(c2w, k, w, h, LON0, SGN).cpu().numpy()
    m = np.ones((h, w), bool); m[:8] = False; m[-8:] = False; m[:, :8] = False; m[:, -8:] = False
    mse = lambda im: float(((im - g)[m] ** 2).mean())
    rows.append(dict(cam=nm, az=round(azel(c2w)[0], 2), el=round(azel(c2w)[1], 2),
                     psnr0=round(10 * math.log10(1 / max(mse(b), 1e-12)), 2),
                     psnr1=round(10 * math.log10(1 / max(mse(a), 1e-12)), 2),
                     hf0=round(hf_grey(b, m), 2), hf1=round(hf_grey(a, m), 2), hfg=round(hf_grey(g, m), 2)))
log('eval: mean psnr %.2f -> %.2f | hf %.2f -> %.2f (pano %.2f)' % (
    np.mean([r['psnr0'] for r in rows]), np.mean([r['psnr1'] for r in rows]),
    np.mean([r['hf0'] for r in rows]), np.mean([r['hf1'] for r in rows]), np.mean([r['hfg'] for r in rows])))
back = [r for r in rows if abs(r['az']) >= 135]
log('back: psnr %.2f -> %.2f | hf %.2f -> %.2f' % (
    np.mean([r['psnr0'] for r in back]), np.mean([r['psnr1'] for r in back]),
    np.mean([r['hf0'] for r in back]), np.mean([r['hf1'] for r in back])))

# 对照图：12 个方位
idx = [round(i * len(CAMS) / 12) % len(CAMS) for i in range(12)]
grid = Image.new('RGB', (3 * 416, len(idx) * 260), (12, 13, 15)); dr = ImageDraw.Draw(grid)
for j, i in enumerate(idx):
    nm, c2w, k, w, h = CAMS[i]
    with torch.inference_mode():
        b = cl.render(c2w, k, w, h)[0][..., :3].clamp(0, 1).cpu().numpy()
        a = c2.render(c2w, k, w, h)[0][..., :3].clamp(0, 1).cpu().numpy()
        g = gt_for(c2w, k, w, h, LON0, SGN).cpu().numpy()
    y = j * 260
    for c_, im in enumerate((g, b, a)):
        grid.paste(Image.fromarray((im * 255 + .5).astype(np.uint8)).resize((416, 240), Image.LANCZOS), (c_ * 416, y + 20))
    r = rows[i]
    dr.text((8, y + 4), 'az %+6.1f  psnr %.2f->%.2f  hf %.2f->%.2f  pano %.2f' % (
        r['az'] if r['az'] <= 180 else r['az'] - 360, r['psnr0'], r['psnr1'], r['hf0'], r['hf1'], r['hfg']), fill=(235, 230, 220))
grid.save(out / '重建对比.jpg', quality=90)
(out / '统计.json').write_text(json.dumps(dict(scene=name, rows=rows, children=int(len(CM)), anchor_max255=dmax), ensure_ascii=False, indent=1))
np.savez_compressed(out / 'cloud.npz', means=c2.means.cpu().numpy(), quats=c2.quats.cpu().numpy(),
                    scales=c2.scales.cpu().numpy(), op=c2.op.cpu().numpy(), col=c2.col.cpu().numpy())
# 加性重建层：父行原样保留，只追加子点；服务把它叠在基础云（和编辑状态）之上
np.savez_compressed(out / 'detail.npz', rows=CP.astype(np.int32),
                    means=c2.means[NB:].cpu().numpy().astype(np.float32), quats=c2.quats[NB:].cpu().numpy().astype(np.float32),
                    scales=c2.scales[NB:].cpu().numpy().astype(np.float32), op=c2.op[NB:].cpu().numpy().astype(np.float32),
                    col=c2.col[NB:].cpu().numpy().astype(np.float16), tgt=float(TGT), fill=float(FILL))
log('done')
