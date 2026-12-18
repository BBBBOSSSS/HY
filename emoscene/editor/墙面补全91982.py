# -*- coding: utf-8 -*-
"""v9.19.82 墙面补全 第十三轮（v13）：等距编辑传输，搬运"编辑后的底色"，块在梯度域里拼接。

  v13：alpha = argmin  sum_edges |grad alpha - phi^* grad y|^2 + (1/ell^2) |alpha - phi^* y|^2,  alpha = y on V
       块内的梯度是 y 的原样拷贝（清晰度、方向、对比度不变），块与块之间的色阶差不再是一条可见的缝，而是由屏蔽泊松方程抹平；
       ell -> 0 时退化为 v12 的直接拼接。子点的一阶球谐（视角相关的明暗）按同一个明暗模型换底色。

      alpha = phi^* y + K( y - (phi^* y)|_V ),     c'_i = s_i * exp(alpha(x_i)),   s_i = c_i / abar(c_i)

  v11 的 rho = log(c'/c) 隐含"整个表面只有一个底色"：比值从白墙搬到橙墙就错了（拱廊：身后白墙变青、橙墙仍是橙）。
  编辑作用在底色（反照率）上：c = s * abar，abar 是原表面的分片常数底色（按原始颜色的色度众数聚类，不看亮度），
  s 是明暗（保留）。值域上 y = log(c'/s)，零空间里搬运的是 y 本身；表面只有一个底色时与 v11 相同。

  图卡：竖直墙是平面图曲线上的广义柱面（可展曲面），(弧长, 高度) 是它的等距展开；从全景中心看墙面星形可见，
        所以按方位角取水平半径的中位数就得到平面图曲线。不再做 RANSAC 平面，一面物理墙只占一段，转角处切段。
  V（值域）= 主视角看得见的墙面 texel，y = 观测到的对数颜色比值。主视角视锥内的行写回时不动 -> 主视角严格不变。
  phi^* y（零空间样本）= 把 y 沿图卡上的分片平移（分片等距）搬到看不见的墙面：键 = 材质尺度的切平面邻域（低分辨率），
        值 = 全分辨率的 y，硬注意力按"和已定内容最连续"选块。块内是 y 的原样拷贝，局部统计严格等于二维编辑。
  K = 屏蔽泊松 (Delta - 1/ell^2)：只修搬运块和 y 在值域边界上的低频残差。
  没有观测的墙段：取图卡上最近的有观测墙段的材质（墙段链上 Potts 先验的后验众数）。
  留出检验：藏一条已编辑带，比较 均值 / v6 小邻域 EM / 传输（无条件、条件）。

usage: 墙面补全91982.v11.py <scene> <jid[,jid...]> <out_dir> [<prev_dir[,prev_dir...]>]
"""
import os, sys, math, json, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree
import 服务91982 as S
from common91942 import quat2mat

name, jids, out = sys.argv[1], sys.argv[2].split(','), Path(sys.argv[3])
prev = Path(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
out.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print('%6.1fs' % (time.time() - T0), *a, flush=True)


H_TEX = int(os.environ.get('WALL_HTEX', '512'))   # strip height in texels (floor .. ceiling)
VER = os.environ.get('WALL_VER', 'v18')
GRAD = os.environ.get('WALL_GRAD', '1') == '1'       # 1 = 块在梯度域里拼接（v13）；0 = 直接拼接（v12）
EPS = .02
CHILD_BUDGET = int(os.environ.get('WALL_CHILDREN', '5000000'))
NMAX = int(os.environ.get('WALL_NMAX', '64'))     # 每个轴最多分几份。v15 及以前 = 10：墙面高斯约 1 cm 够用，天花板/地板的高斯有 5–20 cm，10 份的子点比纹理粗好几倍
LADDER = [.0025, .003, .004, .005, .0065, .008, .01, .013, .017, .022, .03]
# v17：平面图卡（地板/天花板/桌面）上的子点按"从全景中心看过去的张角"定大小：sigma = kappa 个主视角像素。
# 以前的梯子是绝对米数：HY 世界的尺度任意（画廊地板离全景中心 0.48 m，拱廊 1.43 m），同样 2.5 mm 的子点在画廊脚下是 2.6 个评测像素宽的一团。
K_LADDER = [.5, .65, .8, 1., 1.25, 1.6, 2., 2.5, 3.2, 4., 5., 6.5, 8., 10., 13., 16.]
ANG = os.environ.get('WALL_ANG', 'auto')             # auto = 平面图卡按张角、墙面仍按米（与 v16 相同）；0 = 全部按米；1 = 全部按张角
# v17：细分所在的平面。图卡是全景中心的中心投影（一条视线 = 一个 texel），子点在图卡上占多大 = 它从全景中心看过去的张角。
# tangent（v16）= 在表面切平面里细分、法向厚度保持：HY 的高斯有厚度，斜着看地板时每个子点沿视线方向被拉成一条，跨过许多 texel。
# ray = 在垂直于视线的平面里细分，沿视线方向的延伸保持（从全景中心看不见）；父高斯的协方差仍然被子点严格复原。
FRAME = os.environ.get('WALL_FRAME', 'auto')         # auto = 平面图卡用 ray、墙面仍用 tangent（与 v16 相同）
# v17：内容图卡。结构图卡（匹配、分类、K）仍是 tex；内容按主视角自己的最细采样重新取（tex / SS），块搬运在细图卡上原样重放。
FINE_S = os.environ.get('WALL_SS', 'auto'); SS_MAX = 4; FINE_AREA = 2.4e7
SS_OVER = float(os.environ.get('WALL_SS_OVER', '1.5'))     # 细 texel = 主视角最细足迹的 1/1.5：双线性重采样在 1:1 时自己就是半个像素的模糊（拱廊实测主视角区丢 35% 的高频）
# v17：来源的分辨率。把远处（主视角里很小、很糊）的邻域搬到脚下会被放大：每差一个倍频程加 RES 个可辨差。0 = v16
RES = float(os.environ.get('WALL_RES', '4'))
# ---- 材质注意力
ATT_TAU = float(os.environ.get('WALL_TAU_ATT', '0'))          # 0 = 硬最近邻（样本）, tau -> inf 均值
SRC = os.environ.get('WALL_SRC', 'map')                       # 无已知区的平面：map = 每个表面一个潜在材质标签，取后验最大（观测面积最大）的已知平面；
                                                                # pool = 平面内混合（v5b，会成斑块）；nearest = v5 的就近借用
ELL = float(os.environ.get('WALL_ELL', '32'))                  # K 的相关长度（texel），inf = 纯调和（v4）
P_SZ = int(os.environ.get('WALL_P', '9'))                     # 切平面邻域边长（texel）
LIB_MAX = int(os.environ.get('WALL_LIB', '60000'))
ITERS = int(os.environ.get('WALL_ITERS', '4'))
SCALES = [int(v) for v in os.environ.get('WALL_SCALES', '4,2,1').split(',')]
CH_Q = 4096
KNOWN_MIN = int(os.environ.get('WALL_KNOWN_MIN', '500'))     # v15 及以前 = 3000；小表面（桌面）的值域本来就小，小库由传输自己回退
DEV = S.AUX

S.M.load_small()                              # v4 不调用生成模型，big（Qwen-Image-Edit）不加载
sc = S.Scene(name); cl = sc.cloud; N = cl.N
up = -sc.c0[:3, 1]; up = up / np.linalg.norm(up); cam = sc.c0[:3, 3]
X = cl.xyz.astype(np.float64)
base0 = (S.C0 * cl.col[:, 0, :] + .5).cpu().numpy()       # DC colour of every row (view-independent part)
log('scene', name, N, 'rows; depth med %.3f' % sc.depth_med, '| tau %.3f ell %.1f p %d iters %d scales %s lib %d'
    % (ATT_TAU, ELL, P_SZ, ITERS, SCALES, LIB_MAX))


def yaw_cam(a):
    cc = np.eye(4); cc[:3, :3] = np.matmul(S.rot(up, math.radians(a)), sc.c0[:3, :3]); cc[:3, 3] = cam
    return cc


def project(cc, k, w, h, P):
    v = np.matmul(P - cc[:3, 3], cc[:3, :3]); z = v[:, 2]; zz = np.maximum(z, 1e-6)
    u = v[:, 0] / zz * k[0, 0] + k[0, 2]; q = v[:, 1] / zz * k[1, 1] + k[1, 2]
    ok = (z > .02) & (u >= 0) & (u < w) & (q >= 0) & (q < h)
    return np.clip(u.astype(np.int64), 0, w - 1), np.clip(q.astype(np.int64), 0, h - 1), z, ok


@torch.inference_mode()
def seg(img, text):
    args = S.M.sproc(images=Image.fromarray(img), text=text, return_tensors='pt').to(DEV)
    args['pixel_values'] = args['pixel_values'].to(torch.bfloat16)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        res = S.M.sproc.post_process_instance_segmentation(S.M.snet(**args), threshold=.3, mask_threshold=.5,
                                                           target_sizes=[img.shape[:2]])[0]
    return res['masks'].any(0).cpu().numpy() if len(res['scores']) else np.zeros(img.shape[:2], bool)


@torch.inference_mode()
def seg_lab(img, text):
    """SAM 本来就给逐实例掩码：这里不并成一张，而是画成标号图（-1 = 不属于任何实例；分数高的盖住分数低的）。返回 (标号图, 实例数)"""
    args = S.M.sproc(images=Image.fromarray(img), text=text, return_tensors='pt').to(DEV)
    args['pixel_values'] = args['pixel_values'].to(torch.bfloat16)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        res = S.M.sproc.post_process_instance_segmentation(S.M.snet(**args), threshold=.3, mask_threshold=.5,
                                                           target_sizes=[img.shape[:2]])[0]
    lab = torch.full(img.shape[:2], -1, dtype=torch.int16, device=DEV)
    if len(res['scores']):
        for r, k in enumerate(torch.argsort(res['scores'].float()).tolist()): lab[res['masks'][k].bool()] = r
    return lab, int(len(res['scores']))


# ---------------------------------------------------------------- 1. which rows are wall: SAM votes over 12 directions
target = json.loads((S.JOBS / jids[0] / '作业.json').read_text())['found'][0]['target']
_right = sc.c0[:3, 0] / np.linalg.norm(sc.c0[:3, 0]); _fw0 = sc.c0[:3, 2]
_ps = 1. if np.dot(np.matmul(S.rot(_right, .3), _fw0), up) > np.dot(_fw0, up) else -1.       # sign that pitches the camera upward


def view_cam(a, p=0.):
    """全景中心的相机：先抬头 p 度，再绕竖直轴转 a 度（p = 0 时就是 yaw_cam）"""
    if p == 0: return yaw_cam(a)
    cc = np.eye(4); cc[:3, 3] = cam
    cc[:3, :3] = np.matmul(S.rot(up, math.radians(a)), np.matmul(S.rot(_right, _ps * math.radians(p)), sc.c0[:3, :3]))
    return cc


@torch.inference_mode()
def vote(cams, keep=None):
    """每一行在每个视角里是否看得见、是否落在 SAM 掩码里。投影在显卡上做（float64，与 project 同式）：
    一千万行的场景在 CPU 上每个视角要反复申请约 1 GB 的临时数组，40 个视角下本单元的内存压力连续一百多秒超过 50%
    （12-13 实测；主机空闲内存见底时 systemd-oomd 就按这个压力杀掉了本单元）。"""
    Xt = torch.as_tensor(X, device=DEV)
    seen = torch.zeros(N, dtype=torch.int16, device=DEV); hit = torch.zeros(N, dtype=torch.int16, device=DEV)
    fx, fy, cx_, cy_ = (float(sc.kf[0, 0]), float(sc.kf[1, 1]), float(sc.kf[0, 2]), float(sc.kf[1, 2]))
    for cc in cams:
        o, al = cl.render(cc, sc.kf, S.FW, S.FH, depth=True)
        if keep is None: m = torch.as_tensor(seg(S.u8(o[..., :3]), target), device=DEV)
        else:                                     # 物体图卡：留下每个视角的实例标号图、深度、不透明度，之后拼三维实例用
            lb_, n_ = seg_lab(S.u8(o[..., :3]), target); m = lb_ >= 0
            keep.append((cc, lb_.cpu().numpy(), o[..., 3].float().cpu().numpy(), al.float().cpu().numpy(), n_)); del lb_
        v = torch.matmul(Xt - torch.as_tensor(cc[:3, 3], device=DEV), torch.as_tensor(np.ascontiguousarray(cc[:3, :3]), device=DEV))
        z = v[:, 2]; zz = z.clamp_min(1e-6)
        u = v[:, 0] / zz * fx + cx_; q = v[:, 1] / zz * fy + cy_
        ok = (z > .02) & (u >= 0) & (u < S.FW) & (q >= 0) & (q < S.FH)
        ui = u.long().clamp(0, S.FW - 1); qi = q.long().clamp(0, S.FH - 1); del v, u, q, zz
        Dv = o[..., 3][qi, ui]
        vis = ok & (al[qi, ui] > .5) & ((z - Dv).abs() < .04 * Dv.clamp_min(1e-6))
        seen += vis; hit += vis & m[qi, ui]; del z, ok, ui, qi, Dv, vis, m, o, al
    res = ((seen >= 1) & (hit * 2 > seen)).cpu().numpy(), int((seen >= 1).sum())
    del Xt, seen, hit; torch.cuda.empty_cache()
    return res


VFOV = 2 * math.degrees(math.atan(.5 * S.FH / sc.kf[1, 1])); P1 = int(round(.85 * VFOV))
RING = [view_cam(a) for a in range(0, 360, 30)]
SPHERE = RING + [view_cam(a, sg * P1) for sg in (-1, 1) for a in range(0, 360, 30)] + [view_cam(a, sg * 90.) for sg in (-1, 1) for a in (0, 90, 180, 270)]
PL_THR = .015; PL_RTOL = .08; STEEP_COS = .5; TEXF = float(os.environ.get('WALL_TEXF', '2')); AREA_MAX = 6e6
# v18：物体图卡。房间的一面（墙、地板、天花板）是一张铺满房间的曲面；家具是**若干个紧凑的实例**，一个词对应许多把椅子。
# 对实例的并集做 RANSAC / PCA 得到的是"水平的一大片"（12-13 实测：拱廊每个家具词的并集都是 8 x 7 m、法向朝上），图卡判定会被带偏。
# 所以先按三维连通性拆实例。拆完之后一件关键的事成立：同一个词的不同实例之间**存在精确的三维等距**（刚体运动）——
# 实测对齐残差只有物体尺寸的 1-6%（花瓶 1.2%，桌子 2%，地毯 0.8%）。曲面上没有自等距（Theorema Egregium），但实例之间有。
# 于是图卡 = 参考实例自己的小面图册，每个实例占一"格"，格与格之间的搬运就是图册上的平移 —— 和墙面沿墙平移同一件事。
OBJ_ON = os.environ.get('WALL_OBJ', 'auto')          # auto = 紧凑实例自动走物体图卡；0 = 关（与 v17 相同）；1 = 强制
OBJ_FRAC = float(os.environ.get('WALL_OBJ_FRAC', '.25'))  # 最大实例的直径 < 场景直径的这个比例 -> 是"物体"而不是"房间的一面"
INST_SRC = int(os.environ.get('WALL_INST_SRC', '6'))      # 最多几个"源实例"（主视角看得见的）各占一格；其余实例合用一格
INST_SEE = float(os.environ.get('WALL_INST_SEE', '.02'))  # 实例里主视角看得见的行超过这个比例才算源
DANGLE = os.environ.get('WALL_DANGLE', '1') != '0'            # 摆放名下离参考很远的行（长出来的一截）成片的另建自有图册；0 = 留着不改
SETTLE = os.environ.get('WALL_SETTLE', '1') != '0'            # 截尾 ICP 之后放开截尾再收敛（细长物体沿长轴滑动）；0 = 关
ALIGN_TOL = float(os.environ.get('WALL_ALIGN_TOL', '.02'))   # 截尾前向残差 / 参考实例尺寸 超过它（且超过 0.75 个体素）就不算同一个物体
OWN_MAX = int(os.environ.get('WALL_OWN_MAX', '6'))        # 和参考实例不全等的物体（拱廊：扶手椅 对 三人沙发）最多几个各自建图册
OWN_MIN = float(os.environ.get('WALL_OWN_MIN', '.01'))    # 它们至少要占目标行的这个比例
INST_BY = os.environ.get('WALL_INST', 'place')            # place = 多视角 SAM 实例 + 参考实例的刚体摆放（默认）；voxel = 只按体素连通域（v18 第一版）
FMAX = int(os.environ.get('WALL_FMAX', '6'))              # 每个实例最多切几个平面小面
OBJ_THR = float(os.environ.get('WALL_OBJ_THR', '.01'))    # 小面厚度 = 这个比例乘实例直径，与下面取大
OBJ_VOXK = float(os.environ.get('WALL_OBJ_VOXK', '.6'))   # 小面厚度下限 = 这个倍数乘体素边长（体素 = 3 倍点间距）
OBJ_FMIN = float(os.environ.get('WALL_OBJ_FMIN', '.01'))  # 一张小面至少要占参考实例这个比例的行
FAC_TOL = 3.                                              # 离小面多远（以 RANSAC 阈值为单位）之内还算在这张小面上
POS_TOL = float(os.environ.get('WALL_POS_TOL', '1'))      # 物体格之间搬运：优先取"同一个部位"的来源（以重叠宽度为单位）
SCENE_DIAM = float(np.linalg.norm(np.percentile(X, 99, axis=0) - np.percentile(X, 1, axis=0)))


def fit_plane(P, seed=0, n_hyp=2000, thr=None):
    """点集的主平面：RANSAC（阈值随到全景中心的距离放宽：远处的高斯层更厚）+ 主成分重拟合。返回 n, d (n.x = d), 内点"""
    g = torch.Generator(device=DEV).manual_seed(seed)
    Pt = torch.as_tensor(P - cam, device=DEV, dtype=torch.float32); rr = Pt.norm(dim=1); M = len(Pt)
    idx = torch.randint(M, (n_hyp, 3), generator=g, device=DEV)
    a, b, c = Pt[idx[:, 0]], Pt[idx[:, 1]], Pt[idx[:, 2]]
    nn = torch.cross(b - a, c - a, dim=1); ln = nn.norm(dim=1, keepdim=True)
    nn = nn / ln.clamp_min(1e-12); dd = (nn * a).sum(1)
    sub = torch.randint(M, (min(M, 20000),), generator=g, device=DEV)
    tol = (torch.full_like(rr, thr) if thr else PL_THR * rr)
    cnt = ((torch.matmul(Pt[sub], nn.T) - dd[None]).abs() < tol[sub][:, None]).float().sum(0) * (ln[:, 0] > 1e-9)
    k = int(cnt.argmax()); n = nn[k]; d = dd[k]
    for _ in range(3):
        inl = (torch.matmul(Pt, n) - d).abs() < tol
        if int(inl.sum()) < 10: break
        Q = Pt[inl].double(); mu = Q.mean(0); _, v = torch.linalg.eigh(torch.matmul((Q - mu).T, Q - mu) / len(Q))
        n = v[:, 0].float(); d = (n * mu.float()).sum()
    inl = (torch.matmul(Pt, n) - d).abs() < tol
    n = n.cpu().numpy().astype(np.float64); n /= np.linalg.norm(n)
    return n, float(d) + float(np.dot(n, cam)), inl.cpu().numpy()


def anchor_sees(P_):
    ui_, qi_, z_, ok_ = project(sc.c0, sc.k0, S.W0, S.H0, P_); Dv_ = sc.D[qi_, ui_]
    return ok_ & (sc.A[qi_, ui_] > .5) & (np.abs(z_ - Dv_) < .05 * np.maximum(Dv_, 1e-6))


def vox_instances(P_, min_frac=.002, min_abs=200):
    """三维连通实例：体素边长取邻距中位数的 3 倍（同一张曲面上的点连得上，不同物体连不上），26 连通标号。
    返回 (每点的实例号（-1 = 太小的碎块）, 实例数, 体素边长, 最大实例的直径)"""
    rs = np.random.RandomState(0)
    sub = P_[rs.choice(len(P_), min(20000, len(P_)), replace=False)]
    nnd = float(np.median(cKDTree(sub).query(P_[rs.choice(len(P_), min(5000, len(P_)), replace=False)], k=2)[0][:, 1]))
    vox = max(3 * nnd, .015)
    g = np.floor((P_ - P_.min(0)) / vox).astype(np.int64); sh = g.max(0) + 3; g += 1
    if np.prod(sh.astype(float)) > 3e8: return np.zeros(len(P_), np.int64), 1, vox, SCENE_DIAM
    occ = np.zeros(sh, bool); occ[g[:, 0], g[:, 1], g[:, 2]] = True
    lb, n_ = ndimage.label(occ, structure=np.ones((3, 3, 3), bool))
    lid = lb[g[:, 0], g[:, 1], g[:, 2]]; cnt = np.bincount(lid, minlength=n_ + 1)
    keep = np.nonzero(cnt >= max(min_abs, int(min_frac * len(P_))))[0]; keep = keep[keep > 0]
    if not len(keep): return np.zeros(len(P_), np.int64), 1, vox, SCENE_DIAM
    keep = keep[np.argsort(-cnt[keep])]
    remap = np.full(n_ + 1, -1, np.int64); remap[keep] = np.arange(len(keep))
    lab = remap[lid]
    dmax = max(float(np.linalg.norm(P_[lab == k].max(0) - P_[lab == k].min(0))) for k in range(len(keep)))
    return lab, len(keep), vox, dmax


def f80_of(d_, trim=.8):
    k = max(1, int(trim * len(d_))); return float(np.sqrt((np.sort(d_)[:k] ** 2).mean()))


def align_inst(A, treeA, B, iters=24):
    """六自由度：质心 + PCA 粗配（四种主轴翻转）+ ICP。返回 (R, t, 截尾前向残差)，R b + t 落在 a 上。
    残差只看前向（b 的点到 a）并丢掉最远的 20%：残缺的实例（被桌子挡住一半的椅子）反向残差必然大，那是不完整，不是没对齐。"""
    ca, cb = A.mean(0), B.mean(0)
    _, Va = np.linalg.eigh(np.cov((A - ca).T)); _, Vb = np.linalg.eigh(np.cov((B - cb).T))
    Va = Va[:, ::-1]; Vb = Vb[:, ::-1]; best = None
    for s1 in (1, -1):
        for s2 in (1, -1):
            Vb2 = Vb.copy(); Vb2[:, 0] *= s1; Vb2[:, 1] *= s2; Vb2[:, 2] = np.cross(Vb2[:, 0], Vb2[:, 1])
            R_ = np.matmul(Va, Vb2.T); t_ = ca - np.matmul(R_, cb)
            Q = np.matmul(B, R_.T) + t_
            for _ in range(iters):
                d_, j_ = treeA.query(Q); cq, cp = Q.mean(0), A[j_].mean(0)
                U_, _, Vt_ = np.linalg.svd(np.matmul((A[j_] - cp).T, (Q - cq)))
                dR = np.matmul(U_, Vt_)
                if np.linalg.det(dR) < 0: U_[:, -1] *= -1; dR = np.matmul(U_, Vt_)
                Q = np.matmul(Q - cq, dR.T) + cp
                R_ = np.matmul(dR, R_); t_ = cp - np.matmul(dR, cq) + np.matmul(dR, t_)
            r_ = f80_of(treeA.query(Q)[0])
            if best is None or r_ < best[2]: best = (R_.copy(), t_.copy(), r_)
    return best


def yaw_R(th):
    """绕竖直轴转 th 弧度（fwd -> cos fwd + sin lft）"""
    c, s_ = math.cos(th), math.sin(th)
    return np.outer(up, up) + c * (np.outer(fwd, fwd) + np.outer(lft, lft)) + s_ * (np.outer(lft, fwd) - np.outer(fwd, lft))


def icp_upright(A, treeA, Q, R_, t_, iters, trim):
    for _ in range(iters):
        d_, j_ = treeA.query(Q); kp = d_ <= np.quantile(d_, trim)
        qa = A[j_][kp]; qq = Q[kp]; cq, cp = qq.mean(0), qa.mean(0)
        x = qq - cq; y = qa - cp
        x1, x2 = np.matmul(x, fwd), np.matmul(x, lft); y1, y2 = np.matmul(y, fwd), np.matmul(y, lft)
        dR = yaw_R(math.atan2(float((x1 * y2 - x2 * y1).sum()), float((x1 * y1 + x2 * y2).sum())))
        Q = np.matmul(Q - cq, dR.T) + cp; R_ = np.matmul(dR, R_); t_ = cp - np.matmul(dR, cq) + np.matmul(dR, t_)
    return R_, t_, f80_of(treeA.query(Q)[0], trim)


def align_upright(A, treeA, B, n_yaw=24, trim=.8):
    """直立族（四自由度）：立在地上的家具，实例之间只差"绕竖直轴转 + 平移"。六自由度对碎片是欠定的 ——
    阅览室实测 35 个里 27 个被转了 15 度以上（把一块横着的椅面贴到竖着的椅背上），前向残差照样很小，看不出来。
    多个朝向初值 x 两种平移初值（质心对质心；水平质心 + 底面对底面），截尾 ICP，先粗后细。返回 (R, t, 截尾前向残差)"""
    ha, hb = np.matmul(A, up), np.matmul(B, up); cands = []
    for th in np.linspace(0, 2 * math.pi, n_yaw, endpoint=False):
        R_ = yaw_R(th); QB = np.matmul(B, R_.T)
        for mode in (0, 1):
            t_ = A.mean(0) - QB.mean(0)
            if mode == 1: t_ = t_ + up * ((np.percentile(ha, 2) - np.percentile(hb, 2)) - np.dot(t_, up))
            cands.append(icp_upright(A, treeA, (QB + t_)[:1200], R_, t_, 6, trim))        # 粗配只用一部分点
    cands.sort(key=lambda c: c[2]); best = None
    for R_, t_, _ in cands[:4]:
        r = icp_upright(A, treeA, np.matmul(B, R_.T) + t_, R_, t_, 30, trim)
        if best is None or r[2] < best[2]: best = r
    return best


def sam_instances(P_, keep, iou_min=.5, min_inter=30):
    """多视角实例合并：结点 = (视角, SAM 掩码)，带着它在这个视角里看得见的目标行；两个结点在"两边都看得见的行"上
    交并比 >= iou_min 就是同一个三维实例（并查集）。每一行归到它得票最多的那个连通分量。返回 (每行的实例号, 实例数)"""
    L = np.full((len(keep), len(P_)), -2, np.int16)                 # -2 看不见；-1 看得见但不在任何实例里
    for v, (cc, lab_, D_, A_, n_) in enumerate(keep):
        ui_, qi_, z_, ok_ = project(cc, sc.kf, S.FW, S.FH, P_)
        vis = ok_ & (A_[qi_, ui_] > .5) & (np.abs(z_ - D_[qi_, ui_]) < .04 * np.maximum(D_[qi_, ui_], 1e-6))
        L[v, vis] = lab_[qi_[vis], ui_[vis]]
    base = np.cumsum([0] + [k[4] for k in keep]); nn = int(base[-1]); par = np.arange(nn)
    if nn == 0: return np.full(len(P_), -1, np.int64), 0

    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for a in range(len(keep)):
        na = keep[a][4]
        if na == 0: continue
        for b in range(a + 1, len(keep)):
            nb = keep[b][4]
            if nb == 0: continue
            co = (L[a] > -2) & (L[b] > -2)
            if co.sum() < min_inter: continue
            la, lb_ = L[a][co].astype(np.int64), L[b][co].astype(np.int64); both = (la >= 0) & (lb_ >= 0)
            if both.sum() < min_inter: continue
            inter = np.bincount(la[both] * nb + lb_[both], minlength=na * nb).reshape(na, nb)
            uni = np.bincount(la[la >= 0], minlength=na)[:, None] + np.bincount(lb_[lb_ >= 0], minlength=nb)[None] - inter
            for i, j in zip(*np.nonzero((inter >= min_inter) & (inter >= iou_min * uni))):
                ri, rj = find(base[a] + i), find(base[b] + j)
                if ri != rj: par[rj] = ri
    root = np.array([find(i) for i in range(nn)]); uq, inv = np.unique(root, return_inverse=True)
    best = np.zeros(len(P_), np.int32); lab3 = np.full(len(P_), -1, np.int64)
    for c0_ in range(0, len(uq), 64):                              # 分块累计得票，免得 行数 x 分量数 的大矩阵
        blk = np.zeros((len(P_), min(64, len(uq) - c0_)), np.int16)
        for v in range(len(keep)):
            m = np.nonzero(L[v] >= 0)[0]
            if not len(m): continue
            c_ = inv[base[v] + L[v][m]] - c0_; ok_ = (c_ >= 0) & (c_ < blk.shape[1])
            np.add.at(blk, (m[ok_], c_[ok_]), 1)
        bm = blk.max(1); up_ = bm > best; lab3[up_] = c0_ + blk.argmax(1)[up_]; best[up_] = bm[up_]
    return lab3, int(len(uq))


# 图卡的类型由目标表面与重力的关系决定：陡的（竖直）表面沿平面图曲线展开成柱面（墙、门、柜面）；
# 不陡的（水平）表面本身就是平面（地板、天花板、桌面）。两者都是等距展开。
VOTE = os.environ.get('WALL_VOTE', 'auto')          # ring = 只用水平一圈（v15）；sphere = 再加俯仰两圈和正上正下；auto = 平面图卡用 sphere
wall, n_seen = vote(RING)
MODE = os.environ.get('WALL_CHART', 'auto'); n_dom = None; gate = None
if MODE == 'auto':
    if wall.sum() < 2000: wall, n_seen = vote(SPHERE); VOTE = 'done'
    n_dom = fit_plane(X[wall])[0] if wall.sum() >= 2000 else up
    MODE = 'plane' if abs(float(np.dot(n_dom, up))) >= STEEP_COS else 'cyl'
    # 物体图卡的判据（v18）：目标得是"房间里重复摆放的物体"，不是"房间的一面"。两条都要满足：
    #  1) 最大的连通件比房间小得多（家具 0.10-0.18 倍场景直径；地板/天花板/一面墙 0.36-0.47，实测）；
    # 14 个目标实测：家具（长椅 0.107、阅览室椅 0.134、阅览室桌 0.138、拱廊桌 0.142、沙发 0.176）与
    # 房间的一面（天花板 0.379/0.415/0.939、墙 0.471/0.871/0.975、地板 0.422/0.503/0.941）中间隔着一倍多，0.25 落在空档里。
    # 想再加一条"目标是不是一整片板"好把桌面留给平面图卡的，两种量都试过、都分不开（14 个目标实测）：
    # 主平面 RANSAC 内点比 椅子 0.71 / 桌面 0.68 / 地板 0.78；局部法向一致度 桌面 0.09 / 椅子 0.09 / 墙 0.09
    #（HY 的高斯本身厚、噪声大，局部法向不可靠）。所以只留尺寸这一条。
    # 拱廊地板按旧的 0.5 判据被误判成物体后，对理想渲染从 27.7 掉到 18.9 dB —— 这是把阈值收紧的原因。
    if OBJ_ON != '0' and wall.sum() >= 600:
        _l, _n, _v, _d = vox_instances(X[np.nonzero(wall)[0]])
        gate = dict(largest_instance_m=round(_d, 2), scene_m=round(SCENE_DIAM, 2), size_frac=round(_d / max(SCENE_DIAM, 1e-6), 3),
                    instances=int(_n), voxel=round(_v, 3),
                    thresholds=dict(size_frac=OBJ_FRAC))
        gate['obj'] = OBJ_ON == '1' or gate['size_frac'] < OBJ_FRAC
        if gate['obj']: MODE = 'obj'
        log('object chart gate:', json.dumps(gate))
        del _l
    if os.environ.get('WALL_GATE_ONLY'): log('gate only: chart type would be %s' % MODE); sys.exit(0)
VKEEP = []
if VOTE == 'sphere' or (VOTE == 'auto' and MODE in ('plane', 'obj')): wall, n_seen = vote(SPHERE, keep=VKEEP if MODE == 'obj' else None)
log('chart type %s (dominant normal . up = %s); vote views: %s; vertical fov %.0f deg' % (
    MODE, None if n_dom is None else round(float(np.dot(n_dom, up)), 3), 'ring' if VOTE in ('ring',) or (VOTE == 'auto' and MODE == 'cyl') else 'sphere', VFOV))
log('wall rows by multi-view SAM vote:', int(wall.sum()), 'of', n_seen, 'seen')

# ---------------------------------------------------------------- 2. 可展开图卡：竖直墙 = 平面图曲线上的广义柱面
# 世界是从全景中心生成的，墙面对中心星形可见：水平半径 r(phi) 单值。沿平面图曲线的弧长 s 和高度 h 就是墙面的等距展开
# （可展曲面），不需要 RANSAC 平面；同一面物理墙只占一段，不会被拆成互相重叠的多张图。
NB = int(os.environ.get('WALL_NB', '3600')); JUMP = .06; MIN_BIN = 6; GAP_FILL = 12; GAPC = 2
RTOL = .15; SM_BINS = 2.; CORNER_DEG = 35.; FINE = float(os.environ.get('WALL_FINE', '2.5'))
widx = np.nonzero(wall)[0]
fwd = sc.c0[:3, 2] - np.dot(sc.c0[:3, 2], up) * up; fwd /= np.linalg.norm(fwd); lft = np.cross(up, fwd)
cam_h = cam - np.dot(cam, up) * up; dphi = 2 * np.pi / NB


def polar(P_):
    d = P_ - cam; a = np.matmul(d, fwd); b = np.matmul(d, lft)
    return -np.arctan2(b, a), np.hypot(a, b), np.matmul(P_, up)      # phi grows to the right; phi = -pi is behind the camera


if MODE == 'cyl':
    phi_w, rad_w, hgt_w = polar(X[widx])
    h_lo, h_hi = np.percentile(hgt_w, [.5, 99.5]); tex = (h_hi - h_lo) / H_TEX
    bk = np.clip(((phi_w + np.pi) / dphi).astype(int), 0, NB - 1)      # unrolled bins; the cut KCUT is chosen below
    order = np.argsort(bk, kind='stable'); bs = bk[order]; rs_ = rad_w[order]
    st_ = np.searchsorted(bs, np.arange(NB)); en_ = np.searchsorted(bs, np.arange(NB), side='right')
    rmed = np.full(NB, np.nan)
    for k in range(NB):
        if en_[k] - st_[k] >= MIN_BIN: rmed[k] = np.median(rs_[st_[k]:en_[k]])
    # 展开一个闭合的房间必须剪一刀：剪在离正后方最近的真实边界（缺口或深度跳变）上，没有就剪在正后方
    nanm = np.isnan(rmed); prev_ = np.roll(rmed, 1)
    with np.errstate(invalid='ignore'):
        cand = np.nonzero(~nanm & (np.roll(nanm, 1) | (np.abs(rmed - prev_) > JUMP * np.minimum(rmed, prev_))))[0]
    KCUT = int(cand[np.argmin(np.minimum(cand, NB - cand))]) if len(cand) else 0
    rmed = np.roll(rmed, -KCUT)
    k = 0
    while k < NB:                                  # short gaps whose two sides agree are bridged; long gaps / jumps cut the chart
        if not np.isnan(rmed[k]): k += 1; continue
        j = k
        while j < NB and np.isnan(rmed[j]): j += 1
        if 0 < k and j < NB and j - k <= GAP_FILL and abs(rmed[j] - rmed[k - 1]) < JUMP * min(rmed[j], rmed[k - 1]) * (j - k + 1):
            rmed[k:j] = np.interp(np.arange(k, j), [k - 1, j], [rmed[k - 1], rmed[j]])
        k = j
    k = 0
    while k < NB:                                  # median filter inside every contiguous valid stretch (keeps steps)
        if np.isnan(rmed[k]): k += 1; continue
        j = k
        while j < NB and not np.isnan(rmed[j]): j += 1
        rmed[k:j] = ndimage.median_filter(rmed[k:j], 5, mode='nearest'); k = j
    runs = []; run_of_bin = np.full(NB, -1); k = 0
    while k < NB:
        if np.isnan(rmed[k]): k += 1; continue
        j = k + 1
        while j < NB and not np.isnan(rmed[j]) and abs(rmed[j] - rmed[j - 1]) < JUMP * min(rmed[j], rmed[j - 1]): j += 1
        if j - k >= 8:
            ph = -np.pi + (KCUT + np.arange(k, j) + .5) * dphi
            Pk = cam_h + rmed[k:j, None] * (np.cos(-ph)[:, None] * fwd + np.sin(-ph)[:, None] * lft)
            Pk = ndimage.gaussian_filter1d(Pk, SM_BINS, axis=0, mode='nearest')
            s_ = np.concatenate([[0.], np.cumsum(np.maximum(np.linalg.norm(np.diff(Pk, axis=0), axis=1), 1e-9))])
            run_of_bin[k:j] = len(runs)
            runs.append(dict(k0=k, k1=j, P=Pk, s=s_, r=np.linalg.norm(Pk - cam_h, axis=1),
                             s_lo=-.5 * (s_[1] - s_[0]), s_hi=s_[-1] + .5 * (s_[-1] - s_[-2])))
        k = j


    def run_s(r, t):                               # fractional bin index (relative to the run) -> arc length
        n = len(r['s']); i = np.clip(np.floor(t).astype(int), 0, n - 2); f = np.clip(t - i, -.5, 1.5)
        return r['s'][i] + f * (r['s'][i + 1] - r['s'][i])


    def run_t(r, s):                               # arc length -> fractional bin index
        n = len(r['s']); i = np.clip(np.searchsorted(r['s'], s, side='right') - 1, 0, n - 2)
        return i + np.clip((s - r['s'][i]) / (r['s'][i + 1] - r['s'][i]), -.5, 1.5)


    def run_P(r, t):
        n = len(r['s']); i = np.clip(np.floor(t).astype(int), 0, n - 2); f = (t - i)[:, None]
        return r['P'][i] + f * (r['P'][i + 1] - r['P'][i])


    def run_r(r, t):
        n = len(r['s']); i = np.clip(np.floor(t).astype(int), 0, n - 2); f = t - i
        return r['r'][i] + f * (r['r'][i + 1] - r['r'][i])


    # corners: where the floor-plan curve turns by more than CORNER_DEG over +-a of arc length -> segment (= one wall) borders
    planes = []; off = 0; a_len = .12 * (h_hi - h_lo); du = 8 * tex; na = max(1, int(round(a_len / du)))
    for i, r in enumerate(runs):
        r['off'] = off; r['W'] = int(math.ceil((r['s_hi'] - r['s_lo']) / tex))
        uj = np.arange(0, r['s'][-1], du); Pj = run_P(r, run_t(r, uj)); cuts = []
        if len(uj) > 2 * na + 1:
            t1 = Pj[na:-na] - Pj[:-2 * na]; t2 = Pj[2 * na:] - Pj[na:-na]
            cs_ = (t1 * t2).sum(1) / np.maximum(np.linalg.norm(t1, axis=1) * np.linalg.norm(t2, axis=1), 1e-12)
            ang = np.degrees(np.arccos(np.clip(cs_, -1, 1)))
            pk = (ang > CORNER_DEG) & (ang == ndimage.maximum_filter1d(ang, 2 * na + 1))
            cuts = [int(round((uj[na + q] - r['s_lo']) / tex)) for q in np.nonzero(pk)[0]]
        cuts = [0] + [c for c in sorted(set(cuts)) if 16 < c < r['W'] - 16] + [r['W']]
        for a_, b_ in zip(cuts[:-1], cuts[1:]):
            tm = run_t(r, np.array([r['s_lo'] + .5 * (a_ + b_) * tex]))[0]
            az_ = -math.degrees(-np.pi + (KCUT + r['k0'] + tm + .5) * dphi)
            planes.append(dict(off=off + a_, W=b_ - a_, run=i, az=(az_ + 180.) % 360. - 180.))
        off += r['W'] + GAPC
    Wst = off
    log('chart cut at bin %d (%.0f deg from straight behind): %d runs, %d segments (walls) [(az, width)]: %s' % (
        KCUT, min(KCUT, NB - KCUT) * 360. / NB, len(runs), len(planes), [(round(p['az']), round(p['W'] * tex, 2)) for p in planes]))
    log('strip %d x %d texels, texel %.4f' % (H_TEX, Wst, tex))

def to_plane(P_, n, d):
    """从全景中心沿视线投到平面 n.x = d 上（和墙面图卡一样：同一条视线上的各层取同一个 texel）；t = 距离比，1 = 本来就在平面上"""
    v = P_ - cam; den = np.matmul(v, n); t = (d - float(np.dot(n, cam))) / np.where(np.abs(den) < 1e-12, 1e-12, den)
    return cam + t[:, None] * v, t


facets = []
if MODE == 'plane':
    Pw_ = X[widx]; rem = np.ones(len(widx), bool); nmin = max(2000, .1 * len(widx)); skipped = 0
    while len(facets) < 4 and rem.sum() >= nmin:
        n_, d_, inl = fit_plane(Pw_[rem], seed=len(facets) + skipped)
        if inl.sum() < nmin: break
        if float(np.dot(n_, cam)) - d_ < 0: n_, d_ = -n_, -d_                # normal towards the pano centre
        ri = np.nonzero(rem)[0]
        dup = any(abs(float(np.dot(n_, f_['n']))) > .98 and abs(d_ - f_['d']) < 2 * PL_THR * float(np.median(np.linalg.norm(Pw_[f_['idx']] - cam, axis=1)))
                  for f_ in facets)                                               # 同一个面的另一层高斯，不是新的面
        if dup or abs(float(np.dot(n_, up))) < STEEP_COS:                     # 目标上陡的那部分（桌子侧板）这一版不展开
            rem[ri[inl]] = False; skipped += 1
            if skipped > 3: break
            continue
        Pp, t_ = to_plane(Pw_, n_, d_); mem = rem & (t_ > 0) & (np.abs(t_ - 1) < PL_RTOL)
        c_ = Pp[mem].mean(0); e1 = fwd - np.dot(fwd, n_) * n_
        if np.linalg.norm(e1) < 1e-3: e1 = lft - np.dot(lft, n_) * n_
        e1 /= np.linalg.norm(e1); e2 = np.cross(n_, e1)
        q_ = Pp[mem] - c_; uv = np.stack([np.matmul(q_, e1), np.matmul(q_, e2)], 1)
        _, v_ = np.linalg.eigh(np.cov(uv.T)); t1 = v_[0, 1] * e1 + v_[1, 1] * e2; t1 /= np.linalg.norm(t1); t2 = np.cross(n_, t1)
        a_ = np.matmul(q_, t1); b_ = np.matmul(q_, t2)
        facets.append(dict(n=n_, d=d_, c=c_, t1=t1, t2=t2, a=np.percentile(a_, [.5, 99.5]), b=np.percentile(b_, [.5, 99.5]),
                           rows=int(mem.sum()), idx=np.nonzero(mem)[0]))
        rem &= ~mem
    assert facets, 'no non-steep plane in the target'
    # texel：主视角在这个表面上"沿表面方向"的像素足迹的中位数的 1/TEXF（图卡比主视角细一倍，和墙面图卡的比例一致）
    fpl = []
    for f_ in facets:
        Pr = Pw_[f_['idx']]; ui, qi, z, ok = project(sc.c0, sc.k0, S.W0, S.H0, Pr); Dv = sc.D[qi, ui]
        v = ok & (sc.A[qi, ui] > .5) & (np.abs(z - Dv) < .05 * np.maximum(Dv, 1e-6))
        vd = Pr - sc.c0[:3, 3]; vd /= np.maximum(np.linalg.norm(vd, axis=1, keepdims=True), 1e-12)
        fpl.append(((z / sc.k0[0, 0]) / np.maximum(np.abs(np.matmul(vd, f_['n'])), .05))[v])
    fpl = np.concatenate(fpl)
    tex = float(np.median(fpl)) / TEXF if len(fpl) >= 500 else float(np.median(np.linalg.norm(Pw_ - cam, axis=1))) / sc.k0[0, 0] / TEXF
    area = sum((f_['a'][1] - f_['a'][0]) * (f_['b'][1] - f_['b'][0]) for f_ in facets) / tex ** 2
    if area > AREA_MAX: tex *= math.sqrt(area / AREA_MAX)
    planes = []; off = 0; GAPC = 2
    for k_, f_ in enumerate(facets):
        f_['a'] = f_['a'] + np.array([-2., 2.]) * tex; f_['b'] = f_['b'] + np.array([-2., 2.]) * tex
        f_['off'] = off; f_['W'] = int(math.ceil((f_['a'][1] - f_['a'][0]) / tex)); f_['H'] = int(math.ceil((f_['b'][1] - f_['b'][0]) / tex))
        planes.append(dict(off=off, W=f_['W'], run=k_, az=(-math.degrees(float(polar(f_['c'][None])[0][0])) + 180.) % 360. - 180., steep=False))
        off += f_['W'] + GAPC
    Wst = off; H_TEX = max(f_['H'] for f_ in facets)
    log('planar atlas: %d facets (rows, n.up, height above the pano centre, W x H texels): %s; %d steep parts skipped; %d of %d target rows uncharted' % (
        len(facets), [(f_['rows'], round(float(np.dot(f_['n'], up)), 3), round(float(np.dot(f_['c'] - cam, up)), 2), f_['W'], f_['H']) for f_ in facets],
        skipped, int(rem.sum()), len(widx)))
    log('strip %d x %d texels, texel %.4f (anchor along-surface footprint median %.4f, %d visible rows)' % (
        H_TEX, Wst, tex, float(np.median(fpl)) if len(fpl) else -1, len(fpl)))
elif MODE == 'obj':
    # ---- v18 物体图卡 ----------------------------------------------------------------------------------------
    # 单张曲面没有自等距，但"同一个物体的不同摆放"之间有精确的刚体等距。所以：
    # 1) 碎片 = 多视角 SAM 实例 ∩ 体素连通域（世界只在从全景中心看得见的地方有高斯，一把椅子常常只剩椅背上沿或半个椅面）；
    # 2) 参考实例 = 主视角看得见最多的那块（二维编辑就改在它身上）；
    # 3) 摆放 = 把参考实例搬到别处的刚体运动。每块碎片提一个候选（先试直立族，不行再试六自由度），
    #    然后贪心选出"解释了最多还没被解释的行"的那些摆放 —— 同一把椅子的几块碎片会落到同一个摆放上，不会各走各的；
    # 4) 和参考实例不全等的物体（拱廊的"沙发"里既有扶手椅也有三人沙发）不硬套参考的图册，各自切自己的平面小面图册；
    # 5) 图卡 = 参考图册的若干"格"（看得见的摆放各一格、看不见的合用一格）+ 各个不全等物体自己的格。
    #    参考格之间的搬运 = 图册上的平移，带"同一个部位"的先验；自有格没有这个先验，改用占用罚（和 v16 的水平面一样）。
    Pw_ = X[widx]; see_w = anchor_sees(Pw_); nW = len(Pw_)
    labV, nV, vox_, dmax_ = vox_instances(Pw_)
    if INST_BY == 'place' and not VKEEP: vote(RING if VOTE == 'ring' else SPHERE, keep=VKEEP)
    labS, nS = sam_instances(Pw_, VKEEP) if INST_BY == 'place' else (np.full(nW, -1, np.int64), 0)
    key = np.where(labS >= 0, (labS + 1) * (nV + 2) + (labV + 1), np.where(labV >= 0, labV + 1, 0))
    uq_, inv_, cn_ = np.unique(key, return_inverse=True, return_counts=True)
    pmin = max(100, int(.001 * nW)); okp = (uq_ > 0) & (cn_ >= pmin); npc = int(okp.sum())
    remap = np.full(len(uq_), -1, np.int64); remap[np.argsort(-(cn_ * okp), kind='stable')[:npc]] = np.arange(npc)
    piece = remap[inv_]; del key, uq_, inv_, cn_, remap
    assert npc > 0, 'no instance in the target'
    pc_row = np.bincount(piece[piece >= 0], minlength=npc); pc_see = np.bincount(piece[(piece >= 0) & see_w], minlength=npc)
    refp = int(np.argmax(pc_see)) if pc_see.max() > 0 else 0
    Pr = Pw_[piece == refp]; muR = Pr.mean(0); diamR = float(np.linalg.norm(Pr.max(0) - Pr.min(0)))
    rs_ = np.random.RandomState(0)
    sub_ = lambda Q, n=4000: Q[rs_.choice(len(Q), min(n, len(Q)), replace=False)]
    Asub = sub_(Pr, 6000); treeA = cKDTree(Asub)
    tol_fit = max(ALIGN_TOL * diamR, .75 * vox_); tol_e = 1.5 * tol_fit
    lo_, hi_ = Asub.min(0) - tol_e, Asub.max(0) + tol_e

    def explain(R_, t_):
        """这个摆放下每一行到参考实例的距离（落在参考包围盒外的记无穷）"""
        d = np.full(nW, np.inf, np.float32)
        for i0 in range(0, nW, 400000):
            Q = np.matmul(Pw_[i0:i0 + 400000], R_.T) + t_; inb = ((Q >= lo_) & (Q <= hi_)).all(1)
            if inb.any(): d[i0:i0 + 400000][inb] = treeA.query(Q[inb], workers=-1)[0]
        return d

    def settle(B, R_, t_):
        """截尾 ICP 允许两成的点悬空，细长的物体（长椅）可以沿长轴滑出去一截而残差不变（孔径问题）。
        从截尾的解出发把截尾逐步放开再收敛；判据是"落在参考实例上的点的比例"，变多了才采用。只动直立族的四个自由度。"""
        fit = lambda R1, t1: float((treeA.query(np.matmul(B, R1.T) + t1)[0] < tol_e).mean())
        e0 = fit(R_, t_); R1, t1 = R_, t_
        for tr_, it_ in ((.9, 15), (.97, 25), (1., 25)):
            R1, t1, _ = icp_upright(Asub, treeA, np.matmul(B, R1.T) + t1, R1, t1, it_, tr_)
        e1 = fit(R1, t1)
        return (R1, t1, e0, e1) if e1 > e0 + .005 else (R_, t_, e0, e0)

    def propose(Pk, trim):
        B = sub_(Pk); r = align_upright(Asub, treeA, B, trim=trim)
        if r[2] <= tol_fit:
            if trim >= .8 and SETTLE: R1, t1, _, _ = settle(B, r[0], r[1]); return (R1, t1, r[2], 'up')
            return (r[0], r[1], r[2], 'up')
        if trim < .8: return None
        r = align_inst(Asub, treeA, B)
        return (r[0], r[1], r[2], '6d') if r[2] <= tol_fit else None

    cand = [(np.eye(3), np.zeros(3), 0., 'ref')]; Dc = [explain(np.eye(3), np.zeros(3))]
    sel = [0]; un = ~(Dc[0] < tol_e); n_prop = [0, 0]
    for rnd in range(3 if INST_BY == 'place' else 1):
        # 第一轮：碎片从大到小，整块提一个候选，已经被选中的摆放解释了七成以上的碎片跳过（同一把椅子的另一块）；
        # 之后：碎片里还没被解释的那部分再提（两把椅子连成一块时，一次只能对上一把）
        grp = [np.nonzero((piece == k) & (un if rnd else True))[0] for k in range(npc) if k != refp or rnd]
        grp.sort(key=lambda g_: -len(g_)); added = 0
        for g_ in grp:
            if len(g_) < (50 if rnd == 0 else pmin) or len(cand) >= 200: continue
            if rnd == 0 and un[g_].mean() < .3: continue
            r = propose(Pw_[g_], .8 if rnd == 0 else .5); n_prop[0] += 1
            if r is None: continue
            d = explain(r[0], r[1]); e = d < tol_e; n_prop[1] += 1
            if (e & un).sum() < max(pmin, .3 * e.sum()): continue          # 大部分行已经被别的摆放解释了 = 重复的候选
            cand.append(r); Dc.append(d); sel.append(len(cand) - 1); un &= ~e; added += 1
        if not added: break
    Dsel = np.stack([Dc[c] for c in sel]); lab = np.where(Dsel.min(0) < tol_e, Dsel.argmin(0), -1).astype(np.int64); del Dsel, Dc
    RT = [(cand[c][0], cand[c][1]) for c in sel]; KIND = ['ref'] * len(sel); FAM = [cand[c][3] for c in sel]
    # 碎片级归属：一块碎片过半的行被解释 = 它和参考全等，剩下的行（参考实例上没有的那一面）跟着最近的已解释行走；
    # 不过半 = 不全等的物体，零星对上的行不算数，整块另外建图册
    own_pc = []
    for k in range(npc):
        m = piece == k; ex = m & (lab >= 0)
        if ex.sum() >= .5 * m.sum():
            rest_ = m & (lab < 0)
            if rest_.any(): lab[rest_] = lab[ex][cKDTree(Pw_[ex]).query(Pw_[rest_], workers=-1)[1]]
        else: lab[m] = -1; own_pc.append(k)
    lab[piece < 0] = -1
    # 每个摆放用它名下的全部行再精修一次（比一块碎片定得准）
    FIT0 = [None] * len(sel)
    for i in range(1, len(sel)):
        m = lab == i
        if m.sum() < 50: continue
        B = sub_(Pw_[m]); R_, t_ = RT[i]
        if FAM[i] == 'up':
            r = icp_upright(Asub, treeA, np.matmul(B, R_.T) + t_, R_, t_, 20, .8)
            if r[2] <= tol_fit: RT[i] = (r[0], r[1])
            if SETTLE: R1, t1, e0, e1 = settle(B, *RT[i]); RT[i] = (R1, t1); FIT0[i] = round(e0, 3)
    FITF = [round(float((treeA.query(np.matmul(sub_(Pw_[lab == i]), RT[i][0].T) + RT[i][1])[0] < tol_e).mean()), 3) if (lab == i).any() else 0. for i in range(len(sel))]
    cnt_row = np.array([int((lab == i).sum()) for i in range(len(sel))]); cnt_see = np.array([int(see_w[lab == i].sum()) for i in range(len(sel))])
    yaw_ = [round(math.degrees(math.atan2(float(np.dot(np.matmul(R_, fwd), lft)), float(np.dot(np.matmul(R_, fwd), fwd)))), 1) for R_, _ in RT]
    log('instances: %d voxel components, %d SAM multi-view instances -> %d pieces; reference = piece #%d (%d rows, %d anchor-visible, %.2f m); '
        'fit tolerance %.4f m; %d of %d proposals fit -> %d placements (%d upright, %d six-dof), rows %s, yaw %s; '
        'share of each placement\'s rows that lies on the reference %s (before settling %s)'
        % (nV, nS, npc, refp, pc_row[refp], pc_see[refp], diamR, tol_fit, n_prop[1], n_prop[0], len(sel), FAM.count('up'), FAM.count('6d'),
           cnt_row.tolist()[:40], yaw_[:40], FITF[:40], FIT0[:40]))

    def facet_atlas(Pp, thr_):
        """一个实例的平面小面图册：依次 RANSAC 出最大的平面，小面内取主轴坐标（沿小面法向的正交投影，不限朝向）"""
        fl = []; rem = np.ones(len(Pp), bool); nmin_o = max(120, int(OBJ_FMIN * len(Pp))); mu_ = Pp.mean(0)
        while len(fl) < FMAX and rem.sum() >= nmin_o:
            n_, d_, inl = fit_plane(Pp[rem], seed=len(fl), thr=thr_)
            if inl.sum() < nmin_o: break
            if d_ - float(np.dot(n_, mu_)) < 0: n_, d_ = -n_, -d_          # 法向朝外（背离实例质心）
            mem = rem & (np.abs(np.matmul(Pp, n_) - d_) < thr_)
            if mem.sum() < nmin_o: rem[np.nonzero(rem)[0][inl]] = False; continue
            c_ = Pp[mem].mean(0); e1 = fwd - np.dot(fwd, n_) * n_
            if np.linalg.norm(e1) < 1e-3: e1 = lft - np.dot(lft, n_) * n_
            e1 /= np.linalg.norm(e1); e2 = np.cross(n_, e1)
            q_ = Pp[mem] - c_; uv = np.stack([np.matmul(q_, e1), np.matmul(q_, e2)], 1)
            _, v_ = np.linalg.eigh(np.cov(uv.T)); t1 = v_[0, 1] * e1 + v_[1, 1] * e2; t1 /= np.linalg.norm(t1); t2 = np.cross(n_, t1)
            a_ = np.matmul(q_, t1); b_ = np.matmul(q_, t2)
            fl.append(dict(n=n_, d=float(d_), c=c_, t1=t1, t2=t2, a=np.percentile(a_, [.5, 99.5]), b=np.percentile(b_, [.5, 99.5]),
                           rows=int(mem.sum()), n_up=round(float(np.dot(n_, up)), 3)))
            rem &= ~mem
        return fl

    thr_o = max(OBJ_THR * diamR, OBJ_VOXK * vox_)
    ofac = facet_atlas(Pr, thr_o)
    assert ofac, 'no planar facet on the reference instance'
    # 不全等的物体：按行数取前 OWN_MAX 个，各自切图册
    # 悬空的行：归在某个摆放名下，但在这个摆放下离参考实例很远 —— 比参考长出一截的长椅、参考那把椅子上没有的那一面。
    # 它们在参考图册上没有位置（以前就留着不改，画廊背面那条长椅有一端一直是白的）；成片的同样各自建图册
    ogrp = [np.nonzero(piece == k)[0] for k in own_pc]; n_dang = 0
    if DANGLE:
        for i in range(1, len(sel)):
            m = np.nonzero(lab == i)[0]
            if not len(m): continue
            d = treeA.query(np.matmul(Pw_[m], RT[i][0].T) + RT[i][1], workers=-1)[0]
            dg = m[d > 2 * tol_e]; n_dang += len(dg)
            if len(dg) >= max(pmin, OWN_MIN * nW): ogrp.append(dg)
    own = []
    for g_ in sorted(ogrp, key=lambda g_: -len(g_)):
        if len(own) >= OWN_MAX or len(g_) < max(pmin, OWN_MIN * nW): continue
        Pk = Pw_[g_]; thr_k = max(OBJ_THR * float(np.linalg.norm(Pk.max(0) - Pk.min(0))), OBJ_VOXK * vox_)
        fk = facet_atlas(Pk, thr_k)
        if not fk: continue
        lab[g_] = len(RT); RT.append((np.eye(3), np.zeros(3))); KIND.append('own')
        own.append(dict(fac=fk, thr=thr_k, rows=int(len(g_)), seen=int(see_w[g_].sum())))
    ninst = len(RT)
    cnt_row = np.array([int((lab == i).sum()) for i in range(ninst)]); cnt_see = np.array([int(see_w[lab == i].sum()) for i in range(ninst)])
    # texel：参考实例上主视角沿表面方向的像素足迹中位数的 1/TEXF（和墙面、地板同一条规则）
    ui_, qi_, z_, ok_ = project(sc.c0, sc.k0, S.W0, S.H0, Pr); Dv_ = sc.D[qi_, ui_]
    v_s = ok_ & (sc.A[qi_, ui_] > .5) & (np.abs(z_ - Dv_) < .05 * np.maximum(Dv_, 1e-6))
    vdr = Pr - sc.c0[:3, 3]; vdr /= np.maximum(np.linalg.norm(vdr, axis=1, keepdims=True), 1e-12)
    nrw = np.zeros((len(Pr), 3))
    for f_ in ofac:
        m_ = np.abs(np.matmul(Pr, f_['n']) - f_['d']) < FAC_TOL * thr_o
        nrw[m_] = f_['n']
    fp_ = ((z_ / sc.k0[0, 0]) / np.maximum(np.abs((vdr * nrw).sum(1)), .05))[v_s & (nrw != 0).any(1)]
    tex = float(np.median(fp_)) / TEXF if len(fp_) >= 200 else float(np.median(np.linalg.norm(Pr - cam, axis=1))) / sc.k0[0, 0] / TEXF
    # 参考格：看得见的摆放各占一格（各自带来值域），看不见的合用一格
    nplc = len(sel)
    src = [int(k) for k in np.argsort(-cnt_see[:nplc]) if cnt_see[k] > 50 and cnt_see[k] >= INST_SEE * cnt_row[k]][:INST_SRC]
    if 0 not in src: src = [0] + src[:INST_SRC - 1]
    sink = [k for k in range(nplc) if k not in src and cnt_row[k] > 0]
    TILES = [dict(kind='ref', fac=ofac, thr=thr_o, members=[k]) for k in src] + ([dict(kind='ref', fac=ofac, thr=thr_o, members=sink)] if sink else [])
    TILES += [dict(kind='own', fac=o_['fac'], thr=o_['thr'], members=[nplc + i]) for i, o_ in enumerate(own)]
    GAPO = 8                                  # present 的膨胀-腐蚀净外扩 3 个 texel，小面之间的缝要比它宽
    fsets = [ofac] + [o_['fac'] for o_ in own]
    for _ in range(4):                       # 图卡总面积受 AREA_MAX 限制：先按 texel 算出尺寸，超了就按比例放大 texel
        for fs in fsets:
            wt = 0
            for f_ in fs:
                f_['W'] = int(math.ceil((f_['a'][1] - f_['a'][0] + 4 * tex) / tex)); f_['H'] = int(math.ceil((f_['b'][1] - f_['b'][0] + 4 * tex) / tex))
                f_['off0'] = wt; wt += f_['W'] + GAPO
        for T_ in TILES: T_['W'] = sum(f_['W'] + GAPO for f_ in T_['fac'])
        H_TEX = max(f_['H'] for fs in fsets for f_ in fs); area = H_TEX * sum(T_['W'] for T_ in TILES)
        if area <= AREA_MAX: break
        tex *= math.sqrt(area / AREA_MAX)
    off = 0
    for T_ in TILES: T_['off'] = off; off += T_['W']
    Wst = off; Wtile = TILES[0]['W']
    for fs in fsets:
        for f_ in fs:
            f_['a'] = f_['a'] + np.array([-2., 2.]) * tex; f_['b'] = f_['b'] + np.array([-2., 2.]) * tex
    tile_of = np.full(ninst, -1, np.int64)
    for ti, T_ in enumerate(TILES):
        for k in T_['members']: tile_of[k] = ti
    planes = []; PATCH = []; FACOF = []; GAPS = []; XLOC = np.full(Wst, -1, np.int64); FACC = np.full(Wst, -1, np.int64)
    for ti, T_ in enumerate(TILES):
        kr = T_['members'][int(np.argmax([cnt_row[k] for k in T_['members']]))]            # 这一格的代表实例（合用格里行最多的那个）
        Rk, tk = RT[kr]
        for fi, f_ in enumerate(T_['fac']):
            o_ = T_['off'] + f_['off0']
            planes.append(dict(off=o_, W=f_['W'], run=fi, az=0., steep=False, own=T_['kind'] == 'own'))
            PATCH.append(dict(col0=o_, W=f_['W'], c=f_['c'], t1=f_['t1'], t2=f_['t2'], a0=f_['a'][0], b0=f_['b'][0], n=f_['n'], R=Rk, t=tk))
            FACOF.append(fi); GAPS.append((o_ + f_['W'], GAPO))
            if T_['kind'] == 'ref': XLOC[o_:o_ + f_['W']] = f_['off0'] + np.arange(f_['W']); FACC[o_:o_ + f_['W']] = fi
    facets = [dict(rows=f_['rows'], n=f_['n'], d=f_['d'], c=f_['c'], t1=f_['t1'], t2=f_['t2'], a=f_['a'], b=f_['b'],
                   W=f_['W'], H=f_['H'], off=f_['off0'], n_up=f_['n_up']) for f_ in ofac]
    NINST = ninst
    log('object atlas: reference %d facets x %d tiles (%d visible placements + %s) + %d own atlases %s; strip %d x %d, texel %.4f; '
        'reference facets (rows, n.up, WxH): %s; %d of %d target rows in no instance; %d rows dangle off the reference under their placement'
        % (len(ofac), len(TILES) - len(own), len(src), ('%d unseen placements in one tile' % len(sink)) if sink else 'no shared tile',
           len(own), [(o_['rows'], o_['seen'], len(o_['fac'])) for o_ in own], H_TEX, Wst, tex,
           [(f_['rows'], f_['n_up'], '%dx%d' % (f_['W'], f_['H'])) for f_ in ofac], int((lab < 0).sum()), nW, n_dang))
else:
    for p_ in planes: p_['steep'] = True
if MODE != 'obj':
    GAPS = [(r['off'] + r['W'], GAPC) for r in (runs if MODE == 'cyl' else facets)]
    PATCH = [] if MODE == 'cyl' else [dict(col0=f_['off'], W=f_['W'], c=f_['c'], t1=f_['t1'], t2=f_['t2'],
                                           a0=f_['a'][0], b0=f_['b'][0], n=f_['n'], R=None, t=None) for f_ in facets]
    FACOF = list(range(len(PATCH))); NINST = 1


def chart_plane(P_, check=True):
    """world points -> atlas coordinates (texels); every point goes to the facet whose plane it is closest to along its pano ray"""
    cx = np.full(len(P_), -1.); cy = np.full(len(P_), -1.); ok = np.zeros(len(P_), bool); best = np.full(len(P_), np.inf)
    for f_ in facets:
        Pp, t_ = to_plane(P_, f_['n'], f_['d']); q_ = Pp - f_['c']
        x_ = (np.matmul(q_, f_['t1']) - f_['a'][0]) / tex; y_ = (np.matmul(q_, f_['t2']) - f_['b'][0]) / tex
        m = (t_ > 0) & (x_ >= 0) & (x_ < f_['W']) & (y_ >= 0) & (y_ < f_['H']) & (np.abs(t_ - 1) < best)
        if check: m &= np.abs(t_ - 1) < PL_RTOL
        cx[m] = f_['off'] + x_[m]; cy[m] = y_[m]; ok[m] = True; best[m] = np.abs(t_ - 1)[m]
    return cx, cy, ok



CAM_UP = float(np.dot(cam, up))


def chart_cyl(P_, check=True):
    """world points -> strip coordinates (texels); ok = on a run (and, if check, within RTOL of the floor-plan curve).
    墙是有厚度的半透明高斯层：每个点沿"全景中心发出的那条射线"落到墙面曲线上（中心投影），
    同一条视线上的各层取同一个 texel，和主视角观测 y 的方式一致。"""
    ph, rd, hg = polar(P_); tb0 = ((ph + np.pi) / dphi - KCUT) % NB; tb = tb0 - .5
    rid = run_of_bin[np.clip(np.floor(tb0).astype(int), 0, NB - 1)]
    cx = np.full(len(P_), -1.); ok = rid >= 0; hc = hg.copy()
    for i, r in enumerate(runs):
        m = rid == i
        if not m.any(): continue
        t = tb[m] - r['k0']; cx[m] = r['off'] + (run_s(r, t) - r['s_lo']) / tex
        rc = run_r(r, np.clip(t, 0, len(r['s']) - 1))
        hc[m] = CAM_UP + (hg[m] - CAM_UP) * rc / np.maximum(rd[m], 1e-9)
        if check: ok[m] &= np.abs(rd[m] - rc) < RTOL * rc
    return cx, (h_hi - hc) / tex, ok


if MODE == 'obj':
    INST_ROW = np.full(N, -1, np.int64); INST_ROW[widx] = lab; _RTREE = None


    def chart_obj(P_, check=True, inst=None):
        """物体图卡：点先按自己的实例刚体映到参考实例（自有图册的实例不动），再正交投到最近的小面上，最后加上这一格的列偏移。
        inst = 每个点的实例号；没给就取最近的目标行的实例（理想渲染走这条路）"""
        if inst is None: inst = INST_T[_RTREE.query(P_, workers=-1)[1]]
        cx = np.full(len(P_), -1.); cy = np.full(len(P_), -1.); ok = np.zeros(len(P_), bool)
        for k in range(ninst):
            m0 = inst == k
            if not m0.any() or tile_of[k] < 0: continue
            T_ = TILES[tile_of[k]]; Q = np.matmul(P_[m0], RT[k][0].T) + RT[k][1]
            best = np.full(len(Q), np.inf); bx = np.full(len(Q), -1.); by = np.full(len(Q), -1.); bok = np.zeros(len(Q), bool)
            for f_ in T_['fac']:
                dd = np.abs(np.matmul(Q, f_['n']) - f_['d']); q_ = Q - f_['c']
                x_ = (np.matmul(q_, f_['t1']) - f_['a'][0]) / tex; y_ = (np.matmul(q_, f_['t2']) - f_['b'][0]) / tex
                m = (dd < best) & (x_ >= 0) & (x_ < f_['W']) & (y_ >= 0) & (y_ < f_['H'])
                if check: m &= dd < FAC_TOL * T_['thr']
                if not m.any(): continue
                bx[m] = T_['off'] + f_['off0'] + x_[m]; by[m] = y_[m]; bok[m] = True; best[m] = dd[m]
            cx[m0] = bx; cy[m0] = by; ok[m0] = bok
        return cx, cy, ok


chart = chart_cyl if MODE == 'cyl' else (chart_obj if MODE == 'obj' else chart_plane)
cxw, cyw, okw = chart(X[widx], inst=lab) if MODE == 'obj' else chart(X[widx])
rows = widx[okw]; rxN = np.zeros(N); ryN = np.zeros(N); rxN[rows] = cxw[okw]; ryN[rows] = cyw[okw]
if MODE == 'obj': _RTREE = cKDTree(X[rows]); INST_T = INST_ROW[rows]
log('wall rows on the chart: %d of %d (%.1f%% off the curve or in a gap)' % (len(rows), len(widx), 100 - 100. * len(rows) / len(widx)))
speck = np.zeros((H_TEX, Wst), bool)
speck[np.clip(ryN[rows].astype(int), 0, H_TEX - 1), np.clip(rxN[rows].astype(int), 0, Wst - 1)] = True
# centres are a few texels apart: dilate then erode back -> one continuous surface; window openings stay holes
present = ndimage.binary_erosion(ndimage.binary_dilation(speck, iterations=12), iterations=9)
for o_, g_ in GAPS: present[:, o_:o_ + g_] = False
EX_t = torch.as_tensor(present[:, :-1] & present[:, 1:], dtype=torch.float32, device=DEV)   # edges only between wall texels
EY_t = torch.as_tensor(present[:-1] & present[1:], dtype=torch.float32, device=DEV)
_, (iyp, ixp) = ndimage.distance_transform_edt(~present, return_indices=True)            # off-wall -> nearest wall texel

TW = np.zeros((H_TEX, Wst, 3)); NRM = np.zeros((Wst, 3)); NRM[:, 0] = 1
if MODE == 'cyl':
    hh_ = h_hi - (np.arange(H_TEX) + .5) * tex
    for r in runs:
        sl = slice(r['off'], r['off'] + r['W']); s_c = r['s_lo'] + (np.arange(r['W']) + .5) * tex
        Pc_ = run_P(r, run_t(r, s_c)); TW[:, sl] = Pc_[None] + hh_[:, None, None] * up
        tg_ = run_P(r, run_t(r, s_c + 4 * tex)) - run_P(r, run_t(r, s_c - 4 * tex))
        tg_ /= np.maximum(np.linalg.norm(tg_, axis=1, keepdims=True), 1e-12); NRM[sl] = np.cross(up, tg_)
    TAN1 = np.cross(up, NRM); TAN1 /= np.maximum(np.linalg.norm(TAN1, axis=1, keepdims=True), 1e-12)
    TAN2 = np.repeat(up[None], Wst, 0)
else:
    # 平面图册和物体图卡的 texel 世界坐标是同一条式子：c + xa t1 + yb t2，物体图卡再按这一格的实例刚体映回去
    TAN1 = np.zeros((Wst, 3)); TAN1[:, 1] = 1; TAN2 = np.zeros((Wst, 3)); TAN2[:, 2] = 1
    for pt in PATCH:
        sl = slice(pt['col0'], pt['col0'] + pt['W'])
        xa = pt['a0'] + (np.arange(pt['W']) + .5) * tex; yb = pt['b0'] + (np.arange(H_TEX) + .5) * tex
        Pq = pt['c'][None, None] + xa[None, :, None] * pt['t1'][None, None] + yb[:, None, None] * pt['t2'][None, None]
        n_, t1_, t2_ = pt['n'], pt['t1'], pt['t2']
        if pt['R'] is not None:
            Pq = np.matmul(Pq - pt['t'], pt['R']); n_ = np.matmul(n_, pt['R']); t1_ = np.matmul(t1_, pt['R']); t2_ = np.matmul(t2_, pt['R'])
        TW[:, sl] = Pq; NRM[sl] = n_; TAN1[sl] = t1_; TAN2[sl] = t2_
# 评测相机仍在全景中心，俯仰对准目标表面（墙：平视，和之前一样）
_el = np.degrees(np.arcsin(np.clip(np.matmul(X[rows] - cam, up) / np.maximum(np.linalg.norm(X[rows] - cam, axis=1), 1e-9), -1, 1)))
PITCH_EVAL = float(np.clip(5 * round(float(np.median(_el)) / 5), -60, 60)); PITCH_EVAL = 0. if (abs(PITCH_EVAL) < 10 or MODE == 'cyl') else PITCH_EVAL      # 墙面沿用水平一圈（与 v15 及以前的评测相机相同）
log('evaluation ring pitch %.0f deg (median elevation of the target rows %.1f)' % (PITCH_EVAL, float(np.median(_el)))); del _el
a0 = np.median(base0[rows], 0).astype(np.float32)

# ---------------------------------------------------------------- 2b. 原表面的底色场 abar（分片常数）与明暗 s = c / abar
# 涂料的底色是分片常数：色度（对数色度 log R/G, log B/G）的众数就是各片底色，亮度差一律算作明暗（保守：白墙上的阴影不会被当成另一种漆）。
# 每个颜色按自己的色度软分配到众数（连续，不产生椒盐噪声）；众数只有一个时 abar = a0，退化为 v11。
CH_H = float(os.environ.get('WALL_CHROMA_H', '.1'))      # 色度核宽（对数色度单位，约 10% 的色度比）
MODE_MIN = .02                                           # 质量不足 2% 的众数并入最近的众数
SIG_SH = float(os.environ.get('WALL_SIG_SH', 'inf'))     # inf = 明暗是标量（亮度）：色度已用来判定底色，不再重复当作明暗；
                                                         # 有限值 = 逐通道明暗，通道底色 << SIG_SH 时该通道退回亮度明暗；0 = 纯逐通道
ALBEDO = os.environ.get('WALL_ALBEDO', 'modes')          # modes = v12；single = 整个表面一个底色（v11 的假设）


def chroma(C):
    L = np.log(np.clip(C, 0, None) + EPS)
    return np.stack([L[..., 0] - L[..., 1], L[..., 2] - L[..., 1]], -1)


def find_modes(C, h):
    rs = np.random.RandomState(0)
    P = torch.as_tensor(chroma(C[rs.choice(len(C), min(len(C), 40000), replace=False)]), dtype=torch.float32, device=DEV)
    Q = P[:2000].clone()
    for _ in range(80):                                   # mean shift
        w = torch.exp(-torch.cdist(Q, P) ** 2 / (2 * h * h)); Qn = torch.matmul(w, P) / w.sum(1, keepdim=True)
        mv = float((Qn - Q).abs().max()); Q = Qn
        if mv < 1e-4: break
    Q = Q.cpu().numpy(); modes = []
    for q in Q:
        for m in modes:
            if np.linalg.norm(q - m[0]) < h: m[1] += 1; break
        else: modes.append([q.copy(), 1])
    M = np.stack([m[0] for m in modes]); ch = chroma(C)
    while True:
        lab = np.concatenate([((ch[i:i + 200000, None, :] - M[None]) ** 2).sum(-1).argmin(1) for i in range(0, len(ch), 200000)])
        mass = np.bincount(lab, minlength=len(M)) / len(lab)
        if len(M) == 1 or mass.min() >= MODE_MIN: break
        M = np.delete(M, int(mass.argmin()), 0)
    A = np.stack([np.median(C[lab == k], 0) for k in range(len(M))])
    o = np.argsort(-mass)
    return A[o].astype(np.float64), mass[o]


if ALBEDO == 'single': MODE_A, MODE_MASS = a0[None].astype(np.float64), np.ones(1)
else: MODE_A, MODE_MASS = find_modes(base0[rows].astype(np.float64), CH_H)
MODE_A = np.maximum(MODE_A, 0.); MODE_CH = chroma(MODE_A); MODE_LA = np.log(MODE_A + EPS)
log('albedo regions of the original surface (chroma modes, h %.2f): %s' % (
    CH_H, [(np.round(a, 3).tolist(), round(float(m), 3)) for a, m in zip(MODE_A, MODE_MASS)]))


def abar_of(C):
    """分片常数底色：颜色 C (..., 3) 按色度软分配到各众数"""
    ch = chroma(C); d2 = ((ch[..., None, :] - MODE_CH) ** 2).sum(-1)
    w = np.exp(-(d2 - d2.min(-1, keepdims=True)) / (2 * CH_H * CH_H)); w /= w.sum(-1, keepdims=True)
    return np.exp(np.matmul(w, MODE_LA)) - EPS


def shade_of(C):
    """明暗 s = c / abar。默认取标量：c 在 abar 上的最小二乘投影（亮度明暗）。色度已经用来判定底色，
    剩下的色度残差不是可靠的光照颜色（拱廊：灯晕在新墙面上变成粉绿色斑），而且底色很暗的通道逐通道估计是病态的。
    渲染器把每个高斯的颜色在 0 处截断，所以负的直流颜色按 0 处理（否则取幂得到 NaN）。"""
    C = np.maximum(C, 0.); A = abar_of(C)
    sl = np.maximum(((C + EPS) * (A + EPS)).sum(-1, keepdims=True) / ((A + EPS) ** 2).sum(-1, keepdims=True), 1e-6)
    if not np.isfinite(SIG_SH): return np.repeat(sl, 3, -1)
    sv = (C + EPS) / (A + EPS)
    if SIG_SH <= 0: return sv
    w = A * A / (A * A + SIG_SH * SIG_SH)
    return sl * (sv / sl) ** w


# ---- v18：物体图卡上，不同材质的实例各自定底色的亮度水平 ------------------------------------------------------
# 上面的模型只用色度分底色，亮度差一律算明暗 —— 对一面墙是对的（白墙上的阴影不是另一种漆），对"一类物体"不全对：
# 拱廊的"沙发"里，主视角看得见的是一把深棕色扶手椅，看不见的有橙色沙发、绿色沙发。它们色度相近的被并进同一个众数，
# 深棕就被当成"很暗的光照"(s = 0.48)，编辑后的底色 c'/s 冲出 1，搬到亮处的沙发 (s = 1.8) 上 -> 一片过曝的白。
# 规则沿用"色度定底色"这一条：和参考实例色度相同的实例是同一种材质，它和参考之间的亮度差是光照，原样保留
# （阅览室靠窗的椅子本来就该比里面的亮）；色度不同的是另一种材质，它的亮度水平和参考没有可比性，
# 按"换材质"处理 —— 把它自己的明暗中位数归一到 1，只留实例内部的明暗。
INST_ALB = os.environ.get('WALL_INST_ALB', 'auto'); INST_ALB = ('chroma' if MODE == 'obj' else '0') if INST_ALB == 'auto' else INST_ALB
LROW = np.ones(N); LIMG0 = None; INST_L = None; INST_SAME = None
# 色域：上面两条定的是"相对参考的亮度比"。主视角看不见的实例，按这个比例乘上编辑后的底色如果会冲出 1（被截成白），
# 就把它的水平抬到刚好不冲出去为止（它的明暗九成分位 x 编辑后底色的九五分位 <= 1）。只压不抬，看得见的实例不动（主视角一个像素都不能变）。
INST_GAMUT = os.environ.get('WALL_INST_GAMUT', '1') != '0'
if INST_ALB != '0' and MODE == 'obj':
    _sl = shade_of(base0[rows].astype(np.float64))[:, 0]; _ch = chroma(base0[rows].astype(np.float64)); _ir = INST_ROW[rows]
    INST_L = np.ones(ninst); INST_SAME = np.zeros(ninst, bool); _dch = np.full(ninst, -1.); INST_S90 = np.zeros(ninst)
    _cr = np.median(_ch[_ir == 0], 0); _lr = float(np.clip(np.median(_sl[_ir == 0]), 1e-2, 1e2))
    for k in range(ninst):
        _m = _ir == k
        if _m.sum() < 50: INST_L[k] = _lr; INST_SAME[k] = True; continue
        _dch[k] = float(np.linalg.norm(np.median(_ch[_m], 0) - _cr)); INST_SAME[k] = INST_ALB == 'chroma' and _dch[k] < 2 * CH_H
        INST_L[k] = _lr if INST_SAME[k] else float(np.clip(np.median(_sl[_m]), 1e-2, 1e2))
        INST_S90[k] = float(np.quantile(_sl[_m], .9))
    LROW[rows] = np.where(_ir >= 0, INST_L[np.maximum(_ir, 0)], _lr)
    ui_, qi_, z_, ok_ = project(sc.c0, sc.k0, S.W0, S.H0, X[rows]); Dv_ = sc.D[qi_, ui_]
    _v = ok_ & (sc.A[qi_, ui_] > .5) & (np.abs(z_ - Dv_) < .05 * np.maximum(Dv_, 1e-6))
    INST_SEEN = np.bincount(_ir[_v & (_ir >= 0)], minlength=ninst) >= 50; AVQ, AVU = qi_[_v], ui_[_v]
    if _v.any():                              # 主视角图像上每个像素的归一因子（目标区外取最近的，反正用不到）
        _Lm = np.ones((S.H0, S.W0)); _hit = np.zeros((S.H0, S.W0), bool)
        _Lm[qi_[_v], ui_[_v]] = LROW[rows][_v]; _hit[qi_[_v], ui_[_v]] = True
        _, (_iy, _ix) = ndimage.distance_transform_edt(~_hit, return_indices=True); LIMG0 = _Lm[_iy, _ix][..., None]; del _Lm, _hit, _iy, _ix
    log('instance albedo level (%s): reference %.3f; %d of %d instances have the reference chroma (distance < %.2f) and keep its level; '
        'chroma distance to the reference %s; levels divided out %s' % (INST_ALB, _lr, int(INST_SAME.sum()), ninst, 2 * CH_H,
        np.round(_dch, 2).tolist()[:40], np.round(INST_L, 3).tolist()[:40]))
    del _sl, _ch, _ir, _v


def bilin(I, u, q):
    """bilinear sample of image I (H, W, C) at continuous pixel-centre coordinates (u, q)"""
    return np.stack([ndimage.map_coordinates(I[..., c], [q - .5, u - .5], order=1, mode='nearest') for c in range(I.shape[-1])], -1)

# the anchor view of every texel (same for every job)
ui0, qi0, z0, ok0 = project(sc.c0, sc.k0, S.W0, S.H0, TW.reshape(-1, 3))
ui0, qi0, z0, ok0 = [v.reshape(H_TEX, Wst) for v in (ui0, qi0, z0, ok0)]
_v = np.matmul(TW.reshape(-1, 3) - sc.c0[:3, 3], sc.c0[:3, :3]); _z = np.maximum(_v[:, 2], 1e-6)
u0f = (_v[:, 0] / _z * sc.k0[0, 0] + sc.k0[0, 2]).reshape(H_TEX, Wst)      # continuous anchor pixel coordinates of every texel
q0f = (_v[:, 1] / _z * sc.k0[1, 1] + sc.k0[1, 2]).reshape(H_TEX, Wst); del _v, _z
Dv0 = sc.D[qi0, ui0]
vis0 = ok0 & (sc.A[qi0, ui0] > .5) & (np.abs(z0 - Dv0) < .05 * np.maximum(Dv0, 1e-6))
vd_ = TW - sc.c0[:3, 3]; vd_ /= np.maximum(np.linalg.norm(vd_, axis=-1, keepdims=True), 1e-12)
cosi = np.abs((vd_ * NRM[None]).sum(-1)); del vd_
# the anchor resolves this texel: its pixel footprint ALONG THE WALL (foreshortened by the incidence angle) < FINE texels
fine0 = (z0 / sc.k0[0, 0]) / np.maximum(cosi, .05) < FINE * tex
log('neutral wall colour a0', np.round(a0, 3), '| wall texels %.1f%% of the strip | anchor sees %.1f%%, resolves %.1f%% of the wall'
    % (100 * present.mean(), 100. * (vis0 & present).sum() / present.sum(), 100. * (vis0 & present & fine0).sum() / present.sum()))
fp0 = (z0 / sc.k0[0, 0]) / tex                 # anchor pixel footprint on the wall, in texels (>1: the chart is finer than the anchor)
_m = vis0 & present
log('anchor pixel footprint on the visible wall (texels): q10 %.2f q50 %.2f q90 %.2f; along the wall q50 %.2f q90 %.2f' % (
    *np.percentile(fp0[_m], [10, 50, 90]), *np.percentile((fp0 / np.maximum(cosi, .05))[_m], [50, 90])))
# ---- v17：分辨率账
# RESMAP = log2(从全景中心、以主视角的角分辨率看这个 texel 时，一个像素在表面上的线性足迹（两个方向的几何平均），单位 texel)
dcam_ = np.linalg.norm(TW - cam, axis=-1)
RESMAP = (np.log2(np.maximum(dcam_ / (sc.k0[0, 0] * tex), 1e-6)) - .5 * np.log2(np.maximum(cosi, .05))).astype(np.float32); del dcam_
ANG_ON = (MODE != 'cyl') if ANG == 'auto' else ANG == '1'
RAY_ON = (MODE != 'cyl') if FRAME == 'auto' else FRAME == 'ray'
_fa = fp0[vis0 & present & fine0]
if MODE == 'cyl' or FINE_S == '1' or not len(_fa): SS = 1
elif FINE_S == 'auto': SS = int(np.clip(math.ceil(SS_OVER / max(float(np.percentile(_fa, 5)), 1e-3) - .1), 1, SS_MAX))
else: SS = int(FINE_S)
while SS > 1 and H_TEX * Wst * SS * SS > FINE_AREA: SS -= 1
log('content chart: SS = %d (fine texel %.4f; anchor across-footprint in the resolvable range, texels: q05 %.2f q50 %.2f) | children by %s, split frame %s' % (
    SS, tex / SS, *(np.percentile(_fa, [5, 50]) if len(_fa) else (-1, -1)), 'angle' if ANG_ON else 'metres', 'ray' if RAY_ON else 'tangent')); del _fa
UVF = None
if SS > 1:
    # 细图卡每个 texel 中心在主视角图像里的连续像素坐标（平面图卡：直接由平面参数给出），归一化成 grid_sample 的坐标
    with torch.no_grad():
        UVF = torch.zeros(H_TEX * SS, Wst * SS, 2, device=DEV); UVF[:] = -2.
        R0_ = torch.as_tensor(np.ascontiguousarray(sc.c0[:3, :3]), dtype=torch.float64, device=DEV); o0_ = torch.as_tensor(np.ascontiguousarray(sc.c0[:3, 3]), dtype=torch.float64, device=DEV)
        td = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=DEV)
        for pt in PATCH:
            xa = float(pt['a0']) + (torch.arange(pt['W'] * SS, device=DEV, dtype=torch.float64) + .5) * (tex / SS)
            yb = float(pt['b0']) + (torch.arange(H_TEX * SS, device=DEV, dtype=torch.float64) + .5) * (tex / SS)
            for i0 in range(0, H_TEX * SS, 512):
                Pq = td(pt['c'])[None, None] + xa[None, :, None] * td(pt['t1'])[None, None] + yb[i0:i0 + 512, None, None] * td(pt['t2'])[None, None]
                if pt['R'] is not None: Pq = torch.matmul(Pq - td(pt['t']), td(pt['R']))
                v_ = torch.matmul(Pq - o0_, R0_); z_ = v_[..., 2].clamp_min(1e-6)
                UVF[i0:i0 + 512, pt['col0'] * SS:(pt['col0'] + pt['W']) * SS, 0] = ((v_[..., 0] / z_ * float(sc.k0[0, 0]) + float(sc.k0[0, 2])) / S.W0 * 2 - 1).float()
                UVF[i0:i0 + 512, pt['col0'] * SS:(pt['col0'] + pt['W']) * SS, 1] = ((v_[..., 1] / z_ * float(sc.k0[1, 1]) + float(sc.k0[1, 2])) / S.H0 * 2 - 1).float()
                del Pq, v_, z_
        del R0_, o0_
RES_t = torch.as_tensor(RESMAP, device=DEV)
C0c = np.zeros((H_TEX, Wst, 3), np.float32)
C0c[np.clip(ryN[rows].astype(int), 0, H_TEX - 1), np.clip(rxN[rows].astype(int), 0, Wst - 1)] = base0[rows]
_, (iys, ixs) = ndimage.distance_transform_edt(~speck, return_indices=True); C0c = C0c[iys, ixs]; del iys, ixs


def strip_img(F_):
    return (np.clip(F_, 0, 1) * 255 + .5).astype(np.uint8)


Image.fromarray(strip_img(np.where(present[..., None], C0c, .15))).save(out / '条带_原始.jpg', quality=90)
Image.fromarray(strip_img(np.where(present[..., None], abar_of(C0c.astype(np.float64)), .15))).save(out / '条带_底色分区.jpg', quality=90)

# ---------------------------------------------------------------- 原始表面的自相似结构：底色区域
# 编辑沿"原始表面的自相似"搬运：原来底色一样的地方，编辑后也应一样（等变）。为此要知道图卡上每个 texel 属于哪片底色。
# 底色在空间上分片常数：众数标签的连通域，只在尖锐的色度边处分开；平缓的色度漂移（灯晕、互反射）是光照不是底色边界 ——
# 相邻两片若边界两侧 (各退 EDGE_D 个 texel) 的色度阶跃 < CH_H/2 就合并；小于相关长度平方的碎片并入共享边界最长的邻居。
EQUI = os.environ.get('WALL_EQUI', '1') == '1'
EDGE_D = 6


def albedo_regions():
    K = len(MODE_A); ch = chroma(C0c.astype(np.float64)).astype(np.float32)
    if K == 1 or not EQUI:
        return np.where(present, 0, -1).astype(np.int32), np.median(ch[present], 0)[None], np.median(C0c[present], 0)[None], dict(regions=1)
    lab = ((ch[..., None, :] - MODE_CH.astype(np.float32)) ** 2).sum(-1).argmin(-1)
    lab = np.argmax(np.stack([ndimage.uniform_filter(((lab == k) & present).astype(np.float32), 9) for k in range(K)], -1), -1)
    pm = present.astype(np.float32); wsm = np.maximum(ndimage.gaussian_filter(pm, 2.), 1e-6)
    chs = np.stack([ndimage.gaussian_filter(ch[..., c] * pm, 2.) / wsm for c in range(2)], -1)
    comp = np.full((H_TEX, Wst), -1, np.int64); n = 0
    for k in range(K):
        L_, m = ndimage.label((lab == k) & present); comp[L_ > 0] = L_[L_ > 0] - 1 + n; n += m
    n0 = n; d = EDGE_D; keys = []; steps = []
    a, b = comp[:, :-1], comp[:, 1:]; m = (a != b) & (a >= 0) & (b >= 0); yy, xx = np.nonzero(m)
    ok = (xx - d >= 0) & (xx + 1 + d < Wst); yy, xx = yy[ok], xx[ok]
    ok = present[yy, xx - d] & present[yy, xx + 1 + d]; yy, xx = yy[ok], xx[ok]
    keys.append(np.minimum(a[yy, xx], b[yy, xx]) * n + np.maximum(a[yy, xx], b[yy, xx]))
    steps.append(np.linalg.norm(chs[yy, xx - d] - chs[yy, xx + 1 + d], axis=-1))
    a, b = comp[:-1], comp[1:]; m = (a != b) & (a >= 0) & (b >= 0); yy, xx = np.nonzero(m)
    ok = (yy - d >= 0) & (yy + 1 + d < H_TEX); yy, xx = yy[ok], xx[ok]
    ok = present[yy - d, xx] & present[yy + 1 + d, xx]; yy, xx = yy[ok], xx[ok]
    keys.append(np.minimum(a[yy, xx], b[yy, xx]) * n + np.maximum(a[yy, xx], b[yy, xx]))
    steps.append(np.linalg.norm(chs[yy - d, xx] - chs[yy + 1 + d, xx], axis=-1))
    keys = np.concatenate(keys); steps = np.concatenate(steps)
    par = np.arange(n)

    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    o = np.lexsort((steps, keys)); keys, steps = keys[o], steps[o]
    uk, st, cnt = np.unique(keys, return_index=True, return_counts=True)
    med = steps[st + cnt // 2]; soft = 0
    for k_, m_ in zip(uk, med):
        if m_ < .5 * CH_H:
            ra, rb = find(int(k_ // n)), find(int(k_ % n))
            if ra != rb: par[rb] = ra; soft += 1
    # 碎片：并入共享边界最长的邻居（边界长度用所有相邻对，不要求两侧各有 EDGE_D 的余量）
    area = np.bincount(comp[comp >= 0], minlength=n).astype(np.int64)
    root = np.array([find(i) for i in range(n)]); rarea = np.bincount(root, weights=area, minlength=n)
    adj = {}
    for a, b in ((comp[:, :-1], comp[:, 1:]), (comp[:-1], comp[1:])):
        m = (a != b) & (a >= 0) & (b >= 0); ka = root[a[m]]; kb = root[b[m]]; m2 = ka != kb
        u, c = np.unique(np.minimum(ka[m2], kb[m2]) * n + np.maximum(ka[m2], kb[m2]), return_counts=True)
        for k_, c_ in zip(u, c):
            i, j = int(k_ // n), int(k_ % n)
            adj.setdefault(i, {}); adj.setdefault(j, {})
            adj[i][j] = adj[i].get(j, 0) + int(c_); adj[j][i] = adj[j].get(i, 0) + int(c_)
    amin = ELL * ELL if np.isfinite(ELL) else 1024.
    import heapq
    hp = [(rarea[r], int(r)) for r in np.unique(root)]; heapq.heapify(hp); tiny = 0
    while hp:
        ar, r = heapq.heappop(hp)
        if find(r) != r or ar != rarea[r]: continue
        if ar >= amin: break
        nb = {}
        for j, c_ in adj.get(r, {}).items():
            fj = find(j)
            if fj != r: nb[fj] = nb.get(fj, 0) + c_
        if not nb: continue
        t = max(nb, key=nb.get); par[r] = t; rarea[t] += ar; tiny += 1
        at = adj.setdefault(t, {})
        for j, c_ in adj.get(r, {}).items(): at[j] = at.get(j, 0) + c_
        heapq.heappush(hp, (rarea[t], t))
    root = np.array([find(i) for i in range(n)]); ur, inv = np.unique(root, return_inverse=True)
    reg = np.where(comp >= 0, inv[np.clip(comp, 0, None)], -1).astype(np.int32); nr = len(ur)
    order = np.argsort(reg[present], kind='stable'); rs = reg[present][order]
    bnd = np.concatenate([[0], np.nonzero(np.diff(rs))[0] + 1, [len(rs)]])
    chp = ch[present][order]; cp = C0c[present][order]
    rch = np.stack([np.median(chp[bnd[i]:bnd[i + 1]], 0) for i in range(nr)])
    rcol = np.stack([np.median(cp[bnd[i]:bnd[i + 1]], 0) for i in range(nr)])
    return reg, rch, rcol, dict(components=int(n0), merged_soft_edges=int(soft), merged_fragments=int(tiny), regions=int(nr))


REG, REG_CH, REG_COL, reg_info = albedo_regions()
REG_AREA = np.bincount(REG[present], minlength=len(REG_CH))
log('albedo regions on the chart (split only at sharp chroma edges): %s; largest %s' % (json.dumps(reg_info), [
    (np.round(REG_COL[r], 3).tolist(), round(float(REG_AREA[r] / present.sum()), 3)) for r in np.argsort(-REG_AREA)[:8]]))
Image.fromarray(strip_img(np.where(present[..., None], REG_COL[np.clip(REG, 0, None)], .15))).save(out / '条带_底色区域.jpg', quality=90)
_, (iys, ixs) = ndimage.distance_transform_edt(~present, return_indices=True); REGF = REG[iys, ixs]; del iys, ixs   # 给不在墙面上的 texel 也定一个区域（只为取邻域）


CLIP_W = .05; KR_MAX = 12
EDIT_CLS = os.environ.get('WALL_EDIT_CLS', '1') == '1'    # 0 = v14：每个值域区域自成一类


def same_albedo_dist(ca, cb):
    """两个颜色"是同一底色、只差明暗"的偏离：log(ca) - log(cb) 在各通道上的加权方差（成比例 -> 0）。
    接近截断 (>= 1 - CLIP_W) 的通道只给出下界，权重线性降到 0（灯晕把红通道顶到 1 后色度会假装变白）。"""
    ca = np.maximum(ca, 0.); cb = np.maximum(cb, 0.)
    w = np.clip((1. - np.maximum(ca, cb)) / CLIP_W, 0., 1.)
    if (w > .5).sum() < 2: w = np.ones(3)
    d = np.log(ca + EPS) - np.log(cb + EPS); m = (w * d).sum() / w.sum()
    return float((w * (d - m) ** 2).sum() / w.sum())


def correspondence(libm_, Pe):
    """区域到类的对应。值域区域 = 库里 texel 数够一个邻域的底色区域。
    编辑是否"按原始底色区分"由编辑自己说了算：两个值域区域上编辑后的内容若在统计上是同一种东西
    （两者的 SWD 不超过各自内部左右两半之间的 SWD 之和），编辑并没有区分它们 -> 并成一个编辑类。
    只有一个类时不加任何约束（一整幅壁画画过白墙和珊瑚墙：退回纯连续性）。
    零空间的每个底色区域归到原始底色与它最接近的值域区域所在的类。返回 Phi (H, W, Kc) = 类的 one-hot。"""
    cnt = np.bincount(REG[libm_], minlength=len(REG_CH)).astype(np.float64)
    src = [int(r) for r in np.argsort(-cnt) if cnt[r] >= ELL * ELL][:KR_MAX] or [int(np.argmax(cnt))]
    msk = []
    for q in src:
        m = libm_ & (REG == q); me = ndimage.binary_erosion(m, iterations=3)
        msk.append(me if me.sum() >= 500 else m)
    fl = []
    for m in msk:                                          # 区域内部的起伏：沿墙走向切成质量相等的两半
        cs = np.cumsum(m.sum(0)); xm = int(np.searchsorted(cs, cs[-1] / 2.)) + 1
        a = m.copy(); a[:, xm:] = False; b = m.copy(); b[:, :xm] = False
        f = swd(Pe, a, Pe, b, 3) if min(a.sum(), b.sum()) >= 500 else None
        fl.append(0. if f is None else float(f))
    par = list(range(len(src))); pairs = []

    def find(i):
        while par[i] != i: i = par[i]
        return i
    for i in range(len(src)):
        for j in range(i + 1, len(src)):
            d = swd(Pe, msk[i], Pe, msk[j], 4) if EDIT_CLS else None
            same = d is not None and d <= fl[i] + fl[j]
            pairs.append([i, j, d, round(fl[i] + fl[j], 5), bool(same)])
            if same and find(i) != find(j): par[find(j)] = find(i)
    roots = sorted(set(find(i) for i in range(len(src)))); cls_of = np.array([roots.index(find(i)) for i in range(len(src))])
    sig = np.zeros(len(REG_CH), np.int64); dmin = np.zeros(len(REG_CH))
    for r in range(len(REG_CH)):
        if r in src: sig[r] = cls_of[src.index(r)]; continue
        dd = [same_albedo_dist(REG_COL[r], REG_COL[q]) for q in src]
        sig[r] = cls_of[int(np.argmin(dd))]; dmin[r] = min(dd)
    cl = sig[REGF]; null_ = present & ~libm_
    big = [int(r) for r in np.argsort(-REG_AREA) if r not in src][:8]
    info = dict(n_classes=len(roots),
                range_regions=[dict(colour=np.round(REG_COL[q], 3).tolist(), lib_frac=round(float(cnt[q] / max(cnt.sum(), 1)), 3),
                                    cls=int(cls_of[k]), inner_swd=round(fl[k], 5)) for k, q in enumerate(src)],
                pairs_swd_vs_bound=pairs,
                classes=[dict(lib_frac=round(float(sum(cnt[q] for k, q in enumerate(src) if cls_of[k] == c) / max(cnt.sum(), 1)), 3),
                              null_frac=round(float((cl[null_] == c).mean()) if null_.any() else 0., 3)) for c in range(len(roots))],
                null_regions=[dict(colour=np.round(REG_COL[r], 3).tolist(), area=round(float(REG_AREA[r] / present.sum()), 3),
                                   cls=int(sig[r]), dist=round(float(dmin[r]), 4)) for r in big])
    return np.eye(len(roots), dtype=np.float32)[cl], cl, info


del C0c
T = lambda a: torch.as_tensor(np.ascontiguousarray(np.asarray(a, np.float32).transpose(2, 0, 1)), device=DEV)
to_np = lambda t: t.detach().cpu().numpy().transpose(1, 2, 0)


def nsum(y, EX, EY):
    o = torch.zeros_like(y)
    o[..., :, :-1] += EX * y[..., :, 1:]; o[..., :, 1:] += EX * y[..., :, :-1]
    o[..., :-1, :] += EY * y[..., 1:, :]; o[..., 1:, :] += EY * y[..., :-1, :]
    return o


@torch.no_grad()
def screened(f0, M, ell, iters=3000, EX=None, EY=None, R=None):
    """K: kriging under a Matern-type prior of correlation length ell (texels):
    argmin sum_edges (x_q - x_p)^2 + (1/ell^2) sum x^2 over x on M, x = f0 off M (Dirichlet where an edge reaches M).
    Edges only between wall texels -> holes are Neumann. Returns (x, iterations, final relative residual)."""
    kap = 1. / (ell * ell)
    EX = (EX_t if EX is None else EX)[None]; EY = (EY_t if EY is None else EY)[None]
    Mf = M.float()[None]
    deg = nsum(torch.ones_like(Mf), EX, EY)
    A = lambda x: ((deg + kap) * x - nsum(Mf * x, EX, EY)) * Mf
    b = nsum((1 - Mf) * f0, EX, EY) * Mf
    if R is not None:                          # edge residuals r_pq: minimise sum_edges (x_q - x_p - r_pq)^2 instead of (x_q - x_p)^2
        d = torch.zeros_like(f0); rx = EX * R[0]; ry = EY * R[1]
        d[..., :, :-1] -= rx; d[..., :, 1:] += rx; d[..., :-1, :] -= ry; d[..., 1:, :] += ry
        b = b + d * Mf
    x = torch.zeros_like(f0); r = b - A(x); p_ = r.clone(); rs = (r * r).sum(); bn = b.norm().clamp_min(1e-12); it = 0
    for it in range(iters):
        Ap = A(p_); al_ = rs / (p_ * Ap).sum().clamp_min(1e-20); x = x + al_ * p_; r = r - al_ * Ap
        rn = (r * r).sum()
        if rn.sqrt() < 1e-6 * bn: break
        p_ = r + (rn / rs) * p_; rs = rn
    return torch.where(Mf.bool(), x, f0), it + 1, float(rn.sqrt() / bn)


# ---------------------------------------------------------------- 内蕴材质注意力：零空间里的条件样本 g
@torch.no_grad()
def gather_patches(L, ys, xs, p):
    """(C,H,W) 上以 (ys,xs) 为左上角的 p x p 邻域 -> (D, L)，通道顺序与 F.unfold 一致 (C, p*p)"""
    C, H, W = L.shape
    dy, dx = torch.meshgrid(torch.arange(p, device=L.device), torch.arange(p, device=L.device), indexing='ij')
    flat = ((ys[:, None, None] + dy[None]) * W + (xs[:, None, None] + dx[None])).reshape(len(ys), -1)
    o = L.reshape(C, -1)[:, flat.reshape(-1)].reshape(C, len(ys), p * p)
    return o.permute(1, 0, 2).reshape(len(ys), C * p * p).T.contiguous()


class Lib:
    """key/value 库：已知区里完全合法的 p x p 邻域。距离在减去库均值后用 fp16 算（服务全局开着 TF32，fp32 也不精确；
    中心化后点积小、ulp 小），范数和点积走同一条精度路径。"""

    def __init__(self, L, kn, p, gen, cap):
        cnt = F.conv2d(kn[None, None].float(), torch.ones(1, 1, p, p, device=L.device))[0, 0]
        ys, xs = torch.nonzero(cnt >= p * p - .5, as_tuple=True)
        self.n_valid = len(ys); self.ok = len(ys) > 0
        if not self.ok: return
        if len(ys) > cap:
            sel = torch.randperm(len(ys), generator=gen, device=L.device)[:cap]; ys, xs = ys[sel], xs[sel]
        self.raw = gather_patches(L, ys, xs, p)
        self.mu = self.raw.mean(1, keepdim=True)
        self.h = (self.raw - self.mu).half()
        self.k2 = (self.h.float() ** 2).sum(0)[:, None]

    @torch.no_grad()
    def query(self, Q, tau_):
        D_ = Q.shape[0]; outs = []
        for i in range(0, Q.shape[1], CH_Q):
            qh = (Q[:, i:i + CH_Q] - self.mu).half()
            d = self.k2 - 2. * torch.matmul(self.h.T, qh).float() + (qh.float() ** 2).sum(0)[None]
            if tau_ <= 0: outs.append(self.raw[:, d.argmin(0)])
            else: outs.append(torch.matmul(self.raw, torch.softmax(-d / (2. * tau_ * tau_ * D_), 0)))
            del d, qh
        return torch.cat(outs, 1)


def em_step(g, lib, tau_, win, cond):
    """一轮 EM：半步长邻域查询 + 窗加权投票；cond=(Ly, ky) 时把已知 texel 钉回 y（条件采样，保证花纹相位跨边界连续）"""
    C, h, w = g.shape; p = P_SZ; st = max(1, p // 2)
    ph = (-(h - p)) % st; pw = (-(w - p)) % st
    gp = F.pad(g[None], (0, pw, 0, ph), mode='replicate')
    Q = F.unfold(gp, p, stride=st)[0]
    hh, ww = gp.shape[-2], gp.shape[-1]
    o = lib.query(Q, tau_) * win[:, None]
    num = F.fold(o[None], (hh, ww), p, stride=st)
    den = F.fold(win[:, None].expand(-1, Q.shape[1])[None], (hh, ww), p, stride=st)
    g = (num / den.clamp_min(1e-8))[0, :, :h, :w].contiguous()
    if cond is not None: g = torch.where(cond[1][None], cond[0], g)
    return g


def block_pass(g, lib, tau_, st=None, BB=512):
    """最后一遍：每个 st x st 块整块复制它最近邻 patch 的中心块（块内来源连贯，不做重叠平均）"""
    st = st or max(1, P_SZ // 2)
    C, h, w = g.shape; p = P_SZ; r0 = (p - st) // 2
    nby, nbx = math.ceil(h / st), math.ceil(w / st)
    Hp, Wp = (nby - 1) * st + p, (nbx - 1) * st + p
    gp = F.pad(g[None], (r0, Wp - w - r0, r0, Hp - h - r0), mode='replicate')
    out = torch.empty(C, nby * st, nbx * st, device=g.device)
    for b0 in range(0, nbx, BB):
        b1 = min(nbx, b0 + BB)
        Q = F.unfold(gp[..., b0 * st:(b1 - 1) * st + p], p, stride=st)[0]
        V = lib.query(Q, tau_)
        blk = V.reshape(C, p, p, -1)[:, r0:r0 + st, r0:r0 + st, :].reshape(C * st * st, -1)
        out[:, :, b0 * st:b1 * st] = F.fold(blk[None], (nby * st, (b1 - b0) * st), st, stride=st)[0]
        del Q, V, blk
    return out[:, :h, :w].contiguous()


def pool_to(L, s, w):
    """(C,H,W) -> (C,H/s,w)：右侧复制填充到 s 的倍数后平均池化"""
    pad = w * s - L.shape[-1]
    if pad > 0: L = F.pad(L[None], (0, pad, 0, 0), mode='replicate')[0]
    return F.avg_pool2d(L[None], s)[0] if s > 1 else L


@torch.no_grad()
def synth(Lsrc, knlib, Wc, tau_, seed, cond=None, final='block'):
    """材质规律（Lsrc 上 knlib 的邻域）-> 宽 Wc 的一整面样本 (3, H_TEX, Wc)；cond=(Ly (3,H,Wc), ky (H,Wc)) 为该平面的值域"""
    gen = torch.Generator(device=DEV).manual_seed(seed); p = P_SZ
    hw = torch.hann_window(p, periodic=False, device=DEV) + .05
    win = torch.outer(hw, hw).reshape(-1).repeat(3)
    g = None; used = []
    for s in SCALES:
        ws = max(1, math.ceil(Lsrc.shape[-1] / s))
        Ls = pool_to(Lsrc, s, ws); kns = pool_to(knlib[None].float(), s, ws)[0] >= .999
        if min(Ls.shape[-2:]) < p + 2: continue
        lib = Lib(Ls, kns, p, gen, LIB_MAX)
        if not lib.ok: continue
        h, w = max(p, H_TEX // s), max(p, math.ceil(Wc / s))
        cs = None
        if cond is not None:
            ky = pool_to(cond[1][None].float(), s, w)[0]
            if (ky >= .999).any():
                cs = (pool_to(cond[0], s, w)[:, :h, :w], (ky >= .999)[:h, :w])
        if g is None:
            ny, nx = math.ceil(h / p), math.ceil(w / p)
            idx = torch.randint(lib.raw.shape[1], (ny * nx,), generator=gen, device=DEV)
            g = lib.raw[:, idx].T.reshape(ny, nx, 3, p, p).permute(2, 0, 3, 1, 4).reshape(3, ny * p, nx * p)[:, :h, :w]
            g = g.contiguous()
            if cs is not None: g = torch.where(cs[1][None], cs[0], g)
        else:
            g = F.interpolate(g[None], size=(h, w), mode='bilinear', align_corners=False)[0]
            if cs is not None: g = torch.where(cs[1][None], cs[0], g)
        for _ in range(ITERS):
            g = em_step(g, lib, tau_, win, cs)
        used.append(s)
        if s == SCALES[-1] and final == 'block' and tau_ <= 0:
            g = block_pass(g, lib, tau_); used.append('block')
        del lib
    if g is None: return None, used
    if g.shape[-2:] != (H_TEX, Wc):
        g = F.interpolate(g[None], size=(H_TEX, Wc), mode='bilinear', align_corners=False)[0]
    return g, used


def mean_g(Lsrc, knlib, Wc):
    m = Lsrc[:, knlib].mean(1) if knlib.any() else torch.full((3,), math.log(.5 + EPS), device=DEV)
    return m[:, None, None].expand(3, H_TEX, Wc).contiguous()


# ---------------------------------------------------------------- 等距传输：g = y∘phi，phi 是图卡上的分片平移（分片等距）
# 一张画布（整个表面的图卡）、一个库（整个值域）。键 = 材质尺度上的切平面邻域（1/TDS 分辨率），值 = 全分辨率的 y。
# 每一块都是值域里某一块的原样搬运，所以块内的一切局部统计（清晰度、方向、颜色分布）严格等于二维编辑本身；
# 从值域出发、一面墙一面墙向外生长，每块按"和已定内容最连续"选取（硬注意力），所以材质沿表面连续，换材质只会发生在墙的折线处。
DBG = None; LAST_BLOCKS = None
TB = int(os.environ.get('WALL_B', '192')); TDS = 4; NC_MIN = 300; OV_FRAC = .25; COV_MIN = .8
DOF = float(os.environ.get('WALL_DOF', '4')); MAJOR = .15
# 墙面带边界：地脚线和顶线是它的边界。保持边界的等距只有"沿墙走向的平移"，所以块只水平搬运；
# 竖直方向只留一个重叠宽度的松动量（HTOL = 以重叠宽度为单位，<0 表示不限制 = v9）
HTOL = float(os.environ.get('WALL_HTOL', '1'))
# 次序：先连续（和已定内容的差在最优值的 T_EPS 与 T_JND 的可辨差之内），再在同样连续的候选里取高度最接近的
T_JND = float(os.environ.get('WALL_JND', '.03'))
T_EPS = float(os.environ.get('WALL_EPS', '.05')); T_POW = 6.
B_LADDER = (192, 160, 128, 96, 64, 48, 32)
# 占用均匀（保测度的搬运）：值域里每个邻域被搬运的次数应当大致相同，否则"最连续"的那一块（通常是最平淡的一块）会被反复铺满整个零空间。
# 墙面有"同一高度"的先验，来源自然沿墙走遍整个库；水平面上没有这个先验，改由占用来保证：一个来源每多用一次，匹配代价加 OCC 个可辨差。
OCC = float(os.environ.get('WALL_OCC', '1'))
# 物体图卡：参考格都是同一套参数化。先验改成"同一个位置"——取参考图册上同一个小面、同一处坐标的来源，
# 也就是物体上的同一个部位；此时占用罚要关掉（不同实例本来就该拿到同一份材质，不该被推开）。
OBJM = MODE == 'obj'
# 频带规则（v18）：搬运落在同一张平面小面内时，面内平移是这张小面的精确等距（形状没变），整块原样搬；跨小面搬时，
# 块尺度上的明暗起伏是来源那个部位自己的形状（软垫的褶皱、扶手的高光），不属于目的地 —— 只搬它的平稳部分（细纹理 + 区域均值），
# 中间这个频带不搬，留给 K 从值域边界调和延拓。阅览室实测：不这样做，椅背上是一块块搬过来的软垫褶皱，看上去像生肉。
# FLAT = 低通的标准差（以块宽为单位），带阻的上沿取它的 4 倍；0 = 关（整块原样搬，v18e 及以前）
FLAT = float(os.environ.get('WALL_FLAT', '.25')) if OBJM else 0.
XLOC_t = torch.as_tensor(XLOC, device=DEV) if OBJM else None      # 每一列在参考图册里的列号（-1 = 自有图册的格）
FACC_t = torch.as_tensor(FACC, device=DEV) if OBJM else None      # 每一列属于参考图册的第几张小面（-1 = 自有图册的格）
SAME = os.environ.get('WALL_SAME', 'facet')  # 哪种搬运算"形状相同"、整块原样搬：facet = 同一张小面内（面内平移是该小面的精确等距）；part = 图册上相距一个块以内
B_SMALL = (24, 16); NC_SMALL = 30            # 值域很小的表面（桌面）：上面的梯子一个都放不下时才用，样例数下限同时放宽


class TLib:
    """值域里所有完整的 B x B 邻域：键在 1/TDS 分辨率（减去库均值），值是全分辨率的源坐标。cov = 这些邻域盖住了值域的多大比例"""

    def __init__(self, Lsrc, kn, B, gen, cap=40000, nc_min=NC_MIN):
        ds = TDS; b = B // ds; H, W = Lsrc.shape[-2:]; Hc, Wc_ = H // ds * ds, W // ds * ds
        self.ok = False; self.n_valid = 0; self.B = B; self.b = b; self.cov = 0.
        if Hc < B or Wc_ < B: return
        Ls = F.avg_pool2d(Lsrc[None, :, :Hc, :Wc_], ds)[0]
        ms = (F.avg_pool2d(kn[None, None, :Hc, :Wc_].float(), ds)[0, 0] >= .999).float()
        val = F.avg_pool2d(ms[None, None], b, stride=1)[0, 0] >= 1 - .5 / (b * b)
        ys, xs = torch.nonzero(val, as_tuple=True)
        self.n_valid = len(ys)
        if len(ys) < nc_min: return
        cover = F.conv_transpose2d(val[None, None].float(), torch.ones(1, 1, b, b, device=Lsrc.device))[0, 0] > 0
        self.cov = float((cover & (ms > .5)).sum() / ms.sum().clamp_min(1)); self.cover = cover; self.ms = ms > .5
        if len(ys) > cap:
            sel = torch.randperm(len(ys), generator=gen, device=Lsrc.device)[:cap]; ys, xs = ys[sel], xs[sel]
        self.K = gather_patches(Ls, ys, xs, b).T.contiguous()            # (Nc, 3*b*b)
        self.mu = self.K.mean(0, keepdim=True); self.K = self.K - self.mu
        self.K2 = self.K ** 2
        self.ys, self.xs = ys * ds, xs * ds; self.L = Lsrc; self.ok = True


def best_lib(Lsrc, kn, gen, segs, Bmax=None):
    """块的尺度不手调：取值域撑得起的最大邻域 —— 每个主要的值域分量（占值域 >= MAJOR 的墙段）都还能给出
    >= DOF 个互不重叠的样例，且这些邻域仍盖住该分量 >= COV_MIN。邻域不跨墙段（一块 = 一面墙上的一片）。"""
    kn = kn.clone()
    for o, _ in segs:
        if o > 0: kn[:, o] = False
    area = [float(kn[:, o:o + w].sum()) for o, w in segs]; tot = max(sum(area), 1.)
    major = [k for k, a in enumerate(area) if a >= MAJOR * tot]
    fb = None; ds = TDS
    for B in [b_ for b_ in B_LADDER if b_ <= (Bmax or TB)]:
        if any(area[k] < DOF * B * B for k in major): continue
        lib = TLib(Lsrc, kn, B, gen)
        if not lib.ok: del lib; continue
        good = True
        for k in major:
            o, w = segs[k]; sl = slice(o // ds, (o + w) // ds)
            mk = lib.ms[:, sl]
            good &= bool(mk.any()) and float((lib.cover[:, sl] & mk).sum() / mk.sum().clamp_min(1)) >= COV_MIN
        if good: return lib
        if fb is None: fb = lib
        else: del lib
    if fb is None:
        for B in [b_ for b_ in B_SMALL if b_ <= (Bmax or TB)]:
            lib = TLib(Lsrc, kn, B, gen, nc_min=NC_SMALL)
            if lib.ok: return lib
            del lib
    return fb


@torch.no_grad()
def transport(Lc, Vm, libL, libm, segs, need, seed, Bmax=None, Phi=None, wall=None, hprior=None, resmap=None, xloc=None):
    """Phi (2,H,W)：每个 texel 对应的值域底色类的色度；wall (H,W)：墙面 texel。给了 Phi 就先要求来源邻域的原始底色布局
    与目标邻域一致（差别不超过键分辨率的一列），再比连续性 —— 搬运只沿原始表面的自相似进行。
    Lc (3,H,W)：画布上的 y（只在 Vm 上有意义）；Vm (H,W)：值域；(libL, libm)：库；segs = [(off, W)]：墙段（按图卡顺序）；
    need (H,W)：要填的 texel。Vm 上的 y 在匹配时当作已定内容，样本里不钉死（与 y 的残差交给 K）。返回 (g, 说明)"""
    gen = torch.Generator(device=DEV).manual_seed(seed); ds = TDS
    lib = best_lib(libL, libm, gen, segs, Bmax)
    if lib is None: return None, ['none'], None
    B, b = lib.B, lib.b; ov = max(ds, int(round(B * OV_FRAC / ds)) * ds); step = B - ov
    H, Wc = Lc.shape[-2:]; Wp = B + int(math.ceil(max(0, Wc - B) / ds)) * ds
    flatL = None; band = None; n_flat = 0
    if FLAT > 0:
        m_ = libm.float()[None, None]

        def blur(t_, sg):
            r_ = int(math.ceil(3 * sg)); kx = torch.exp(-.5 * (torch.arange(-r_, r_ + 1, device=DEV).float() / sg) ** 2); kx = kx / kx.sum()
            return F.conv2d(F.conv2d(t_, kx[None, None, None, :], padding=(0, r_)), kx[None, None, :, None], padding=(r_, 0))
        s1 = max(1., FLAT * B); s2 = 4. * s1
        lo1 = blur((libL * m_[0])[:, None], s1)[:, 0] / blur(m_, s1)[0].clamp_min(1e-6)
        lo2 = blur((libL * m_[0])[:, None], s2)[:, 0] / blur(m_, s2)[0].clamp_min(1e-6)
        band = (lo1 - lo2) * m_[0]; flatL = libL - band; del lo1, lo2
    num = torch.zeros(3, H, Wp, device=DEV); den = torch.zeros(H, Wp, device=DEV); wbest = torch.zeros(H, Wp, device=DEV)
    gxn = torch.zeros(3, H, Wp - 1, device=DEV); gxd = torch.zeros(H, Wp - 1, device=DEV)      # block gradients, same weights
    gyn = torch.zeros(3, H - 1, Wp, device=DEV); gyd = torch.zeros(H - 1, Wp, device=DEV)
    Vp = torch.zeros(H, Wp, dtype=torch.bool, device=DEV); Vp[:, :Wc] = Vm
    Np = torch.zeros(H, Wp, dtype=torch.bool, device=DEV); Np[:, :Wc] = need
    Y = torch.zeros(3, H, Wp, device=DEV); Y[:, :, :Wc] = Lc * Vm[None]
    Mc = Y.clone(); Fm = Vp.clone()
    ys0 = sorted(set(list(range(0, H - B, step)) + [H - B])); xs0 = sorted(set(list(range(0, Wp - B, step)) + [Wp - B]))
    starts = np.array([o for o, _ in segs])
    seg_of = lambda x: int(np.clip(np.searchsorted(starts, x + B // 2, side='right') - 1, 0, len(segs) - 1))
    by_seg = [[] for _ in segs]
    for x in xs0:
        for y in ys0: by_seg[seg_of(x)].append((y, x))
    Vn = Vp.cpu().numpy(); Nn = Np.cpu().numpy()
    if Vn.any():                               # walls nearest to the range first
        dV = ndimage.distance_transform_edt(~Vn)
        key = [float(dV[:, o:o + w][Nn[:, o:o + w]].min()) if Nn[:, o:o + w].any() else 1e18 for o, w in segs]
    else: key = [float(k) for k in range(len(segs))]
    ramp = torch.arange(B, device=DEV).float() + .5
    nb = 0; cost_sum = 0.; nfree = 0; dy_sum = 0.; trace = []
    lys = lib.ys.float()
    KA = None; adm_sum = 0.
    use = torch.zeros(lib.ms.shape, device=DEV)            # 库里每个键格子已被搬运的次数
    # v17：每个库邻域的分辨率 rk（log2 足迹的均值）；目标块的需求 rt 同样取均值。deficit = (rk - rt)+ 个倍频程 = 这次搬运把观测放大了多少
    blist = []; rstat = []
    Hk_, Wk_ = H // ds * ds, Wc // ds * ds
    Rr = resmap if resmap is not None else (RES_t if tuple(RES_t.shape) == (H, Wc) else torch.zeros(H, Wc, device=DEV))
    rk = F.avg_pool2d(F.avg_pool2d(Rr[None, None, :Hk_, :Wk_], ds), b, stride=1)[0, 0][lib.ys // ds, lib.xs // ds]
    Rm = torch.zeros(H, Wp, device=DEV); Rm[:, :Wc] = Rr
    if Wp > Wc: Rm[:, Wc:] = Rr[:, -1:]
    if Phi is not None and Phi.shape[0] > 1:
        Kr = Phi.shape[0]; Hc_, Wc__ = H // ds * ds, Wc // ds * ds
        cc = max(1, b // 8); ncl = b // cc                 # 区域布局在 ncl x ncl 个格子上比较
        Pcl = F.avg_pool2d(F.avg_pool2d(Phi[None, :, :Hc_, :Wc__], ds), cc, stride=1)[0]
        oc = torch.arange(ncl, device=DEV) * cc
        KA = Pcl[:, (lib.ys // ds)[:, None, None] + oc[None, :, None], (lib.xs // ds)[:, None, None] + oc[None, None, :]]
        KA = KA.permute(1, 0, 2, 3).reshape(len(lib.ys), -1).contiguous(); KA2 = KA ** 2
        PhiP = torch.zeros(Kr, H, Wp, device=DEV); PhiP[:, :, :Wc] = Phi
        Wl = torch.zeros(H, Wp, device=DEV); Wl[:, :Wc] = wall.float()
        tolA = (ds / B) * 2.                               # 布局差一列键分辨率以内算一致（不同区域的 one-hot 距离平方 = 2）
    for si in np.argsort(key, kind='stable'):
        blks = [q for q in by_seg[si] if Nn[q[0]:q[0] + B, q[1]:q[1] + B].any()]
        if not blks: continue
        x_lo = max(0, min(q[1] for q in blks) - 2 * B); x_hi = min(Wp, max(q[1] for q in blks) + 3 * B)
        Fn = Fm[:, x_lo:x_hi].cpu().numpy()
        if Fn.any():                           # inside a wall: grow outward from what is already determined
            dF = ndimage.distance_transform_edt(~Fn)
            blks.sort(key=lambda q: float(dF[q[0]:q[0] + B:8, q[1] - x_lo:q[1] - x_lo + B:8].min()))
        for (y, x) in blks:
            mff = Fm[y:y + B, x:x + B].float()
            wq = F.avg_pool2d(mff[None, None], ds)[0, 0]
            gq = F.avg_pool2d((Mc[:, y:y + B, x:x + B] * mff[None])[None], ds)[0] / wq.clamp_min(1e-6)[None]
            wv = wq.reshape(-1).repeat(3); gv = gq.reshape(-1) - lib.mu[0]
            dy = (lys - y).abs()
            adm = None
            if KA is not None:
                wl = Wl[y:y + B, x:x + B]; wa_ = F.avg_pool2d(wl[None, None], ds * cc)[0, 0]
                pa = F.avg_pool2d((PhiP[:, y:y + B, x:x + B] * wl[None])[None], ds * cc)[0] / wa_.clamp_min(1e-6)[None]
                wa = wa_.reshape(-1).repeat(Kr); pa = pa.reshape(-1)
                if float(wa.sum()) > 1e-6:
                    ca = (torch.mv(KA2, wa) - 2. * torch.mv(KA, wa * pa) + (wa * pa * pa).sum()) / wa.sum()
                    adm = ca <= ca.min() + tolA; adm_sum += float(adm.float().mean())
            flat = hprior is not None and not hprior[si]
            xl_ = -1
            if OBJM:
                xlt = xloc if xloc is not None else XLOC_t
                xl_ = int(xlt[min(x + B // 2, len(xlt) - 1)])
            occ_seg = OCC > 0 and flat and (not OBJM or xl_ < 0)
            if occ_seg: oc = F.avg_pool2d(use[None, None], b, stride=1)[0, 0][lib.ys // ds, lib.xs // ds]
            nm_ = Np[y:y + B, x:x + B]; rb_ = Rm[y:y + B, x:x + B]
            rt = rb_[nm_].mean() if bool(nm_.any()) else rb_.mean()
            dfc = (rk - rt).clamp_min(0); res_seg = RES > 0 and flat
            craw = None
            if float(wv.sum()) < 1e-6:
                good = torch.ones_like(lys, dtype=torch.bool) if adm is None else adm.clone(); nfree += 1
                if res_seg: good = good & (dfc <= dfc[good].min() + .25)
                if occ_seg: good = good & (oc <= oc[good].min() + .5)
            else:
                cost = torch.mv(lib.K2, wv) - 2. * torch.mv(lib.K, wv * gv)
                if adm is not None: cost = cost.masked_fill(~adm, float('inf'))
                c0_ = (wv * gv * gv).sum()
                pen = None
                if occ_seg: pen = OCC * oc
                if res_seg: pen = RES * dfc if pen is None else pen + RES * dfc
                if pen is not None: craw = cost; cost = cost + T_JND * T_JND * wv.sum() * pen
                cmin = cost.min()
                good = cost <= cmin + T_EPS * (cmin + c0_).clamp_min(0) + T_JND * T_JND * wv.sum() + 1e-6
                if craw is None: cost_sum += float((cmin + c0_).clamp_min(0) / wv.sum())
            # 重力在表面切平面里有分量时（墙）"同一高度"才有意义；水平面上重力垂直于表面，面内所有平移都是对称 -> 不加
            if HTOL >= 0 and (hprior is None or hprior[si]): good = good & (dy <= dy[good].min() + HTOL * ov)
            if OBJM and POS_TOL >= 0 and xl_ >= 0:         # 物体上的同一个部位：参考图册里的同一处（只在参考格之间有意义）
                lx_ = xlt[(lib.xs + B // 2).clamp_max(len(xlt) - 1)]
                dpos = torch.hypot(dy, (lx_ - xl_).abs().float()).masked_fill(lx_ < 0, 1e9)
                if bool((good & (lx_ >= 0)).any()): good = good & (dpos <= dpos[good].min() + POS_TOL * ov)
            idx = torch.nonzero(good)[:, 0]
            j = int(idx[int(torch.randint(len(idx), (1,), generator=gen, device=DEV))])
            same_part = False
            if flatL is not None and xl_ >= 0:
                xj_ = min(int(lib.xs[j]) + B // 2, len(xlt) - 1); lxj = int(xlt[xj_])
                if SAME == 'facet':
                    fj_ = int(FACC_t[xj_]); ft_ = int(FACC_t[min(x + B // 2, len(xlt) - 1)])
                    same_part = fj_ >= 0 and fj_ == ft_
                else:
                    same_part = lxj >= 0 and math.hypot(float(lys[j]) - y, lxj - xl_) <= B
            sy, sx = int(lib.ys[j]), int(lib.xs[j]); dy_sum += abs(sy - y)
            use[sy // ds:sy // ds + b, sx // ds:sx // ds + b] += 1.
            use_flat = flatL is not None and not same_part; n_flat += int(use_flat)
            blist.append((int(y), int(x), sy, sx, use_flat)); rstat.append((float(rt), float(rk[j])))
            if craw is not None: cost_sum += float((craw[j] + c0_).clamp_min(0) / wv.sum())
            if DBG is not None:
                ws_ = float(wv.sum())
                trace.append([int(si), int(y), int(x), sy, sx, round(float((cmin + c0_).clamp_min(0) / wv.sum()), 5) if ws_ > 1e-6 else -1,
                              int(good.sum()), round(ws_ / (3 * b * b), 3)])
            C = (flatL if use_flat else lib.L)[:, sy:sy + B, sx:sx + B]
            # block window: ramps over `ov` at every border that is not a canvas border, sharpened (partition-like blending)
            wy = torch.ones(B, device=DEV); wx = torch.ones(B, device=DEV)
            if y > 0: wy = torch.minimum(wy, (ramp / ov).clamp(max=1))
            if y + B < H: wy = torch.minimum(wy, (ramp.flip(0) / ov).clamp(max=1))
            if x > 0: wx = torch.minimum(wx, (ramp / ov).clamp(max=1))
            if x + B < Wp: wx = torch.minimum(wx, (ramp.flip(0) / ov).clamp(max=1))
            w = torch.minimum(wy[:, None], wx[None, :]) ** T_POW
            num[:, y:y + B, x:x + B] += w[None] * C; den[y:y + B, x:x + B] += w
            wxe = torch.minimum(w[:, :-1], w[:, 1:]); wye = torch.minimum(w[:-1], w[1:])
            gxn[:, y:y + B, x:x + B - 1] += wxe[None] * (C[:, :, 1:] - C[:, :, :-1]); gxd[y:y + B, x:x + B - 1] += wxe
            gyn[:, y:y + B - 1, x:x + B] += wye[None] * (C[:, 1:] - C[:, :-1]); gyd[y:y + B - 1, x:x + B] += wye
            wbest[y:y + B, x:x + B] = torch.maximum(wbest[y:y + B, x:x + B], w)
            est = num[:, y:y + B, x:x + B] / den[y:y + B, x:x + B].clamp_min(1e-12)[None]
            Mc[:, y:y + B, x:x + B] = torch.where(Vp[None, y:y + B, x:x + B], Y[:, y:y + B, x:x + B], est)
            Fm[y:y + B, x:x + B] = True; nb += 1
    g = torch.where((den > 0)[None], num / den.clamp_min(1e-12)[None], Y)
    cov_need = Np & (den > 0)
    exact = float(((wbest / den.clamp_min(1e-12)) > .9)[cov_need].float().mean()) if bool(cov_need.any()) else 0.
    info = dict(B=B, blocks=nb, free_blocks=nfree, library_windows=lib.n_valid, library_cover=round(lib.cov, 3),
                mean_match_cost=round(cost_sum / max(1, nb - nfree), 5),
                admissible_frac=(round(adm_sum / max(1, nb), 4) if KA is not None else 1.), filled=round(float(cov_need.sum() / Np.sum().clamp_min(1)), 4),
                single_source_frac=round(exact, 4), mean_vertical_shift_texels=round(dy_sum / max(1, nb), 1))
    global LAST_BLOCKS
    LAST_BLOCKS = dict(B=B, ov=ov, H=H, Wp=Wp, Wc=Wc, blk=blist, band=band)
    if flatL is not None: info['band_rule'] = dict(same=SAME, sigma_texels=[round(s1, 1), round(s2, 1)], flat_blocks=n_flat, same_shape_blocks=nb - n_flat)
    if rstat:
        ra_ = np.array(rstat); df_ = np.maximum(ra_[:, 1] - ra_[:, 0], 0); rmin = float(rk.min()); nearb = ra_[:, 0] < rmin
        # 目标比库里最清楚的邻域还要近（需求更细）的块：选到的来源比"最清楚的来源"糊多少个倍频程
        info['res'] = dict(lib_log2_min=round(rmin, 2), lib_log2_max=round(float(rk.max()), 2), mean_deficit_oct=round(float(df_.mean()), 3),
                           near_blocks=int(nearb.sum()), near_deficit_oct=round(float(df_[nearb].mean()), 3) if nearb.any() else 0.,
                           near_excess_over_sharpest_oct=round(float((ra_[nearb, 1] - rmin).mean()), 3) if nearb.any() else 0.)
    uv = use[lib.cover & lib.ms]
    if len(uv): info['source_use'] = dict(mean=round(float(uv.mean()), 2), cv=round(float(uv.std() / uv.mean().clamp_min(1e-9)), 3),
                                          max=int(uv.max()), unused_frac=round(float((uv == 0).float().mean()), 3))
    # 梯度域拼接用的边残差：r = (块梯度按同样的权重混合) - (混合后图像的梯度)，只在两端都待填的边上非零（缝上）
    nul = Np & ~Vp
    mx = (nul[:, :-1] & nul[:, 1:] & (gxd > 0)).float(); my = (nul[:-1] & nul[1:] & (gyd > 0)).float()
    RX = (gxn / gxd.clamp_min(1e-12)[None] - (g[:, :, 1:] - g[:, :, :-1])) * mx[None]
    RY = (gyn / gyd.clamp_min(1e-12)[None] - (g[:, 1:] - g[:, :-1])) * my[None]
    if DBG is not None: DBG.append(dict(B=B, segs=[list(map(int, sg)) for sg in segs], order=[int(v) for v in np.argsort(key, kind='stable')],
                                        key=[float(min(k, 1e9)) for k in key], trace=trace))
    info['seam_residual_rms'] = round(float(torch.sqrt(((RX ** 2).sum() + (RY ** 2).sum()) / (3 * (mx.sum() + my.sum())).clamp_min(1))), 5)
    return g[:, :, :Wc].contiguous(), info, ((RX[:, :, :Wc - 1].contiguous(), RY[:, :, :Wc].contiguous()) if GRAD else None)


@torch.no_grad()
def assemble_fine(bk, Lsrc_f, s):
    """把结构图卡上定下的块搬运（目标位置、来源位置、窗）在细图卡上原样重放：内容直接取主视角的细采样，窗函数与粗图卡同一条式子"""
    B, ov, H, Wp, Wc = bk['B'], bk['ov'], bk['H'], bk['Wp'], bk['Wc']
    num = torch.zeros(3, H * s, Wp * s, device=DEV); den = torch.zeros(H * s, Wp * s, device=DEV)
    ramp = (torch.arange(B * s, device=DEV).float() + .5) / s
    Lflat_f = None
    if bk.get('band') is not None:
        Lflat_f = Lsrc_f - F.interpolate(bk['band'][None], scale_factor=s, mode='bilinear', align_corners=False)[0]
    for (y, x, sy, sx, *fl) in bk['blk']:
        C = (Lflat_f if (fl and fl[0] and Lflat_f is not None) else Lsrc_f)[:, sy * s:(sy + B) * s, sx * s:(sx + B) * s]
        wy = torch.ones(B * s, device=DEV); wx = torch.ones(B * s, device=DEV)
        if y > 0: wy = torch.minimum(wy, (ramp / ov).clamp(max=1))
        if y + B < H: wy = torch.minimum(wy, (ramp.flip(0) / ov).clamp(max=1))
        if x > 0: wx = torch.minimum(wx, (ramp / ov).clamp(max=1))
        if x + B < Wp: wx = torch.minimum(wx, (ramp.flip(0) / ov).clamp(max=1))
        w = torch.minimum(wy[:, None], wx[None, :]) ** T_POW
        num[:, y * s:(y + B) * s, x * s:(x + B) * s] += w[None] * C; den[y * s:(y + B) * s, x * s:(x + B) * s] += w
    return num[:, :, :Wc * s], den[:, :Wc * s]


def child_counts_old(R, tgt):
    s = cl.scl[R].astype(np.float64)
    order = np.argsort(s, 1); ar = np.arange(len(R)); n = np.ones((len(R), 3), int)
    for j in (1, 2):                            # the two in-plane axes (wall splats are flat)
        ax = order[:, j]; n[ar, ax] = np.clip(np.ceil(s[ar, ax] / tgt), 1, 10).astype(int)
    return n


def wall_children_old(R, n):
    """v3-v7 的细分：沿每个高斯自己最大的两个轴拆（假设墙面高斯是扁的；实测并不扁，只用于重渲染旧结果）"""
    q = cl.quats[torch.as_tensor(R, device=DEV)].cpu().numpy().astype(float)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    Rm = quat2mat(q); s_all = cl.scl[R].astype(np.float64)
    op = cl.op[torch.as_tensor(R, device=DEV)].cpu().numpy().astype(float)
    Pw, Sx, Qq, O, par = [], [], [], [], []
    for key in np.unique(n, axis=0):
        idx = np.nonzero(np.all(n == key, 1))[0]
        grids = [((np.arange(k) - (k - 1) / 2.) if k > 1 else np.zeros(1)) for k in key]
        offs = np.stack(np.meshgrid(*grids, indexing='ij'), -1).reshape(-1, 3)
        s_ = s_all[idx].copy(); a_ = np.zeros_like(s_); fac = np.ones(len(idx))
        for ax in range(3):
            k = key[ax]
            if k > 1:
                child = 1.2 * s_[:, ax] / k
                a_[:, ax] = np.sqrt(np.maximum(s_[:, ax] ** 2 - child ** 2, 0) * 12 / (k * k - 1))
                fac *= s_[:, ax] / (k * child); s_[:, ax] = child
        K = len(offs)
        world = X[R[idx]][:, None, :] + np.einsum('mij,mkj->mki', Rm[idx], offs[None] * a_[:, None, :])
        Pw.append(world.reshape(-1, 3)); Sx.append(np.repeat(s_, K, 0)); Qq.append(np.repeat(q[idx], K, 0))
        O.append(np.repeat(np.clip(op[idx] * np.minimum(fac, 1), 1e-4, .999), K, 0)); par.append(np.repeat(idx, K))
    return dict(means=np.concatenate(Pw), scales=np.concatenate(Sx), quats=np.concatenate(Qq), op=np.concatenate(O),
                par=np.concatenate(par))


def _m2q(m, order):
    """rotation matrices (M,3,3) -> quaternions; order 'wxyz' or 'xyzw'"""
    t = np.stack([1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2],
                  1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1)
    i = t.argmax(1); d = 2 * np.sqrt(np.maximum(t[np.arange(len(m)), i], 1e-20)); q = np.zeros((len(m), 4))
    a = i == 0; q[a] = np.stack([d[a] / 4, (m[a, 2, 1] - m[a, 1, 2]) / d[a], (m[a, 0, 2] - m[a, 2, 0]) / d[a], (m[a, 1, 0] - m[a, 0, 1]) / d[a]], 1)
    a = i == 1; q[a] = np.stack([(m[a, 2, 1] - m[a, 1, 2]) / d[a], d[a] / 4, (m[a, 0, 1] + m[a, 1, 0]) / d[a], (m[a, 0, 2] + m[a, 2, 0]) / d[a]], 1)
    a = i == 2; q[a] = np.stack([(m[a, 0, 2] - m[a, 2, 0]) / d[a], (m[a, 0, 1] + m[a, 1, 0]) / d[a], d[a] / 4, (m[a, 1, 2] + m[a, 2, 1]) / d[a]], 1)
    a = i == 3; q[a] = np.stack([(m[a, 1, 0] - m[a, 0, 1]) / d[a], (m[a, 0, 2] + m[a, 2, 0]) / d[a], (m[a, 1, 2] + m[a, 2, 1]) / d[a], d[a] / 4], 1)
    return q if order == 'wxyz' else q[:, [1, 2, 3, 0]]


_rt = np.linalg.qr(np.random.RandomState(0).randn(64, 3, 3))[0]; _rt *= np.sign(np.linalg.det(_rt))[:, None, None]
Q_ORDER = None
for _o in ('wxyz', 'xyzw'):
    if np.abs(quat2mat(_m2q(_rt, _o)) - _rt).max() < 1e-6: Q_ORDER = _o; break
assert Q_ORDER is not None, 'quat2mat convention not recognised'
log('quaternion order of the scene:', Q_ORDER)


def child_frames(R, ray=None):
    """墙面高斯实测近似球形（三个轴 0.010/0.012/0.013）且半透明，不能假设"最小轴 = 法向"。
    在图卡给出的切平面 (t, up) 里取每个高斯协方差的主轴 e1, e2，法向厚度保持：子点在墙面内各向同性地变小。
    ray：改在垂直于"全景中心 -> 高斯中心"这条视线的平面里取主轴 e1, e2（屏幕上的主轴），并把沿视线的分量对 e1, e2 做回归：
         x = mu + l1 z1 v1 + l2 z2 v2 + s_r z3 r,  v_i = e_i + c_i r（z 独立）——对协方差是恒等分解。细分只动 z1, z2。"""
    q = cl.quats[torch.as_tensor(R, device=DEV)].cpu().numpy().astype(float)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    Rm = quat2mat(q); s = cl.scl[R].astype(np.float64)
    Sig = np.einsum('mij,mj,mkj->mik', Rm, s * s, Rm)
    col_ = np.clip(rxN[R].astype(int), 0, Wst - 1); tng = TAN1[col_]; t2_ = TAN2[col_]
    if RAY_ON if ray is None else ray:
        rv = X[R] - cam; dd = np.linalg.norm(rv, axis=1); rh = rv / np.maximum(dd, 1e-12)[:, None]
        a_ = tng - (tng * rh).sum(1, keepdims=True) * rh; bad = np.linalg.norm(a_, axis=1) < 1e-3
        if bad.any(): a_[bad] = (t2_ - (t2_ * rh).sum(1, keepdims=True) * rh)[bad]
        a_ /= np.maximum(np.linalg.norm(a_, axis=1, keepdims=True), 1e-12); b_ = np.cross(rh, a_)
        qa = np.einsum('mi,mij,mj->m', a_, Sig, a_); qb = np.einsum('mi,mij,mj->m', a_, Sig, b_); qc = np.einsum('mi,mij,mj->m', b_, Sig, b_)
        ang = .5 * np.arctan2(2 * qb, qa - qc); ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
        e1 = ca * a_ + sa * b_; e2 = -sa * a_ + ca * b_
        l1 = np.maximum(np.einsum('mi,mij,mj->m', e1, Sig, e1), 1e-16); l2 = np.maximum(np.einsum('mi,mij,mj->m', e2, Sig, e2), 1e-16)
        c1 = np.einsum('mi,mij,mj->m', rh, Sig, e1) / l1; c2 = np.einsum('mi,mij,mj->m', rh, Sig, e2) / l2
        sr = np.maximum(np.einsum('mi,mij,mj->m', rh, Sig, rh) - c1 * c1 * l1 - c2 * c2 * l2, 1e-16)
        return dict(E=np.stack([e1 + c1[:, None] * rh, e2 + c2[:, None] * rh, rh], -1), s=np.sqrt(np.stack([l1, l2, sr], 1)), d=dd, ray=True)
    a = np.einsum('mi,mij,mj->m', tng, Sig, tng); b = np.einsum('mi,mij,mj->m', tng, Sig, t2_); c = np.einsum('mi,mij,mj->m', t2_, Sig, t2_)
    ang = .5 * np.arctan2(2 * b, a - c); ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
    e1 = ca * tng + sa * t2_; e2 = -sa * tng + ca * t2_; e3 = np.cross(e1, e2)
    l1 = np.einsum('mi,mij,mj->m', e1, Sig, e1); l2 = np.einsum('mi,mij,mj->m', e2, Sig, e2); l3 = np.einsum('mi,mij,mj->m', e3, Sig, e3)
    return dict(E=np.stack([e1, e2, e3], -1), s=np.sqrt(np.maximum(np.stack([l1, l2, l3], 1), 1e-16)), d=np.linalg.norm(X[R] - cam, axis=1))


def child_counts(fr, tgt, nmax=None, ang=None):
    """ang：tgt 是 kappa（子点 sigma = kappa 个主视角像素的张角，随到全景中心的距离线性变大）；否则 tgt 是米（v16 及以前）"""
    t = tgt * fr['d'][:, None] / sc.k0[0, 0] if (ANG_ON if ang is None else ang) else tgt
    return np.clip(np.ceil(fr['s'][:, :2] / t), 1, nmax or NMAX).astype(int)


def wall_children(R, fr, n):
    """In-plane split of rows R in the wall's tangent frame (moment-matched grid, same opacity rule as S.build_children)."""
    op = cl.op[torch.as_tensor(R, device=DEV)].cpu().numpy().astype(float)
    qc = None if fr.get('ray') else _m2q(fr['E'], Q_ORDER)
    Pw, Sx, Qq, O, par = [], [], [], [], []
    for key in np.unique(n, axis=0):
        idx = np.nonzero(np.all(n == key, 1))[0]
        g0 = np.arange(key[0]) - (key[0] - 1) / 2.; g1 = np.arange(key[1]) - (key[1] - 1) / 2.
        offs = np.stack(np.meshgrid(g0, g1, indexing='ij'), -1).reshape(-1, 2); K = len(offs)
        s_ = fr['s'][idx].copy(); a_ = np.zeros((len(idx), 2)); fac = np.ones(len(idx))
        for ax in (0, 1):
            k = key[ax]
            if k > 1:
                child = 1.2 * s_[:, ax] / k
                a_[:, ax] = np.sqrt(np.maximum(s_[:, ax] ** 2 - child ** 2, 0) * 12 / (k * k - 1))
                fac *= s_[:, ax] / (k * child); s_[:, ax] = child
        E = fr['E'][idx]
        world = (X[R[idx]][:, None, :] + (offs[None, :, 0] * a_[:, None, 0])[..., None] * E[:, None, :, 0]
                 + (offs[None, :, 1] * a_[:, None, 1])[..., None] * E[:, None, :, 1])
        if fr.get('ray'):
            # E 的三列不正交：子点协方差 = sum_i s_i^2 E_i E_i^T，再做特征分解得到它自己的朝向和三个轴
            Sc = np.einsum('mik,mk,mjk->mij', E, s_ * s_, E); ev, Vc = np.linalg.eigh(Sc)
            Vc[:, :, 2] *= np.sign(np.linalg.det(Vc))[:, None]
            Pw.append(world.reshape(-1, 3)); Sx.append(np.repeat(np.sqrt(np.maximum(ev, 1e-16)), K, 0)); Qq.append(np.repeat(_m2q(Vc, Q_ORDER), K, 0))
            O.append(np.repeat(np.clip(op[idx] * np.minimum(fac, 1), 1e-4, .999), K, 0)); par.append(np.repeat(idx, K))
            continue
        Pw.append(world.reshape(-1, 3)); Sx.append(np.repeat(s_, K, 0)); Qq.append(np.repeat(qc[idx], K, 0))
        O.append(np.repeat(np.clip(op[idx] * np.minimum(fac, 1), 1e-4, .999), K, 0)); par.append(np.repeat(idx, K))
    return dict(means=np.concatenate(Pw), scales=np.concatenate(Sx), quats=np.concatenate(Qq), op=np.concatenate(O),
                par=np.concatenate(par))


class Assembled:
    """HY rows outside every patch and outside R, the anchor patches' children (solved colours), R's children (dc)."""
    render = S.Cloud.render

    def __init__(self, patches, R=None, ch=None, dc=None, rest=None):
        keep = torch.ones(cl.N, dtype=torch.bool, device=DEV)
        for p in patches: keep[torch.as_tensor(sc.E0[p['rows']], device=DEV)] = False
        if R is not None: keep[torch.as_tensor(R, device=DEV)] = False
        self.sh = cl.sh
        M_, Q_, S_, O_, C_ = [cl.means[keep]], [cl.quats[keep]], [cl.scales[keep]], [cl.op[keep]], [cl.col[keep]]
        for p in patches:
            c = S.patch_children(sc, p)
            g = torch.as_tensor(sc.E0[p['rows']], device=DEV)[c['par']]
            col = cl.col[g].clone()
            if p.get('dc') is not None: col[:, 0, :] = p['dc']
            M_.append(c['means']); Q_.append(c['quats']); S_.append(c['scales']); O_.append(c['op']); C_.append(col)
        if R is not None:
            t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=DEV)
            col = cl.col[torch.as_tensor(R[ch['par']], dtype=torch.long, device=DEV)].clone(); col[:, 0, :] = t(dc)
            if rest is not None: col[:, 1:, :] = t(rest)
            M_.append(t(ch['means'])); Q_.append(t(ch['quats'])); S_.append(t(ch['scales'])); O_.append(t(ch['op']))
            C_.append(col)
        self.means, self.quats, self.scales = torch.cat(M_), torch.cat(Q_), torch.cat(S_)
        self.op, self.col = torch.cat(O_), torch.cat(C_); self.N = len(self.means)
        self.n_patch = self.N - int(keep.sum()) - (len(ch['par']) if R is not None else 0)



NULLROWS = os.environ.get('WALL_NULLROWS', 'exact')       # exact = 主视角算子的列支撑（v16）；frustum = 视锥 + 4 sigma 余量（v15）


def anchor_weights(asm):
    """主视角算子 A_0 的列支撑：每个高斯对主视角图像的总权重 = d(sum I_0)/d(c_i)。颜色取常数（SH 系数全 0 -> 0.5，
    不触发渲染器对颜色的截断），权重只由几何和不透明度决定。恰好为 0 的高斯在主视角里不出现：它们才是零空间里的行。"""
    col = torch.zeros_like(asm.col).requires_grad_(True)
    asm.render(sc.c0, sc.k0, S.W0, S.H0, colors=col)[0].sum().backward()
    return col.grad[:, 0, :].abs().sum(-1).detach().cpu().numpy()


EXACT_TOL = float(os.environ.get('WALL_EXACT_TOL', '0'))
# 画框边界：足迹跨出主视角画框的行只有一部分落在值域里，整行不动就会在画框外留下一圈原色。
# 12-13 实测（画廊天花板，高斯大）：把父高斯换成一格子点本身就让主视角边缘变 64/255（子点是盒形分布，不是钟形），
# 投影 200 轮后剩 1.88/255（57 个像素 > 1/255，都在画框边上，其余像素恰为 0），灰带消失、各视角覆盖率 0.97 -> 1.00。
# 但 11 个地板/天花板/桌面作业里只有 2 个（都在画廊）收敛到容差内，其余残差停在 3.7–124/255 后自动退回 —— 不稳，所以默认 keep。
# 要真正去掉这一圈，得先有"外观不变的细分"（子点按父高斯的钟形分布取不透明度），或者让主视角贴片那一步把跨画框的行一并解掉。
# project = 把这些行也细分，子点先取补全纹理 x0，再做 x = x0 + A0^+ (y - A0 x0)：对主视角有权重的那些颜色做最小改动，使主视角图像回到 y；
# keep = 整行不动（严格 0/255，留一圈原色）
BORDER = os.environ.get('WALL_BORDER', 'keep')
BORDER_TOL = float(os.environ.get('WALL_BORDER_TOL', '2.55'))    # 投影后主视角允许的最大偏差（/255）= 动态范围的 1%；达不到就整圈退回 keep（严格 0）
BORDER_IT = int(os.environ.get('WALL_BORDER_IT', '200'))


def split_rows(Rset, tgt, nmax=None, ang=None, ray=None):
    fr_ = child_frames(Rset, ray); return wall_children(Rset, fr_, child_counts(fr_, tgt, nmax, ang))


def screen_sigma(means, quats, scales, n=200000, seed=0):
    """从全景中心看过去，每个高斯在垂直于视线的平面里的长轴 sigma，单位 = 主视角像素（随机取 n 个）。这就是它在图卡上横跨多少。"""
    i = np.random.RandomState(seed).choice(len(means), min(n, len(means)), replace=False)
    q = quats[i].astype(np.float64); q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12); Rm = quat2mat(q); s_ = scales[i].astype(np.float64)
    Sg = np.einsum('mij,mj,mkj->mik', Rm, s_ * s_, Rm)
    rv = means[i] - cam; dd = np.maximum(np.linalg.norm(rv, axis=1), 1e-12); rh = rv / dd[:, None]
    a_ = np.cross(rh, up); a_ /= np.maximum(np.linalg.norm(a_, axis=1, keepdims=True), 1e-12); b_ = np.cross(rh, a_)
    qa = np.einsum('mi,mij,mj->m', a_, Sg, a_); qb = np.einsum('mi,mij,mj->m', a_, Sg, b_); qc = np.einsum('mi,mij,mj->m', b_, Sg, b_)
    lam = .5 * (qa + qc) + np.sqrt(np.maximum(.25 * (qa - qc) ** 2 + qb * qb, 0))
    return np.sqrt(np.maximum(lam, 0)) / dd * sc.k0[0, 0]


def cat_children(a, b, off):
    return {k_: np.concatenate([a[k_], b[k_] + (off if k_ == 'par' else 0)]) for k_ in a}


def border_project(asm, idx, y):
    """CGLS：在 asm 的第 idx 行的直流颜色上求 min |x - x0| s.t. A0 x = y。A0 对颜色是仿射的（没碰到渲染器对负颜色的截断时），
    所以 A0 p = (render(x + t p) - render(x)) / t；A0^T r 由反向传播给出。返回 (解, 每轮的最大残差)"""
    it_ = torch.as_tensor(idx, dtype=torch.long, device=DEV); yt = torch.as_tensor(y, device=DEV)
    col = asm.col.clone()

    def fwd_bwd():
        c = col.clone().requires_grad_(True)
        I = asm.render(sc.c0, sc.k0, S.W0, S.H0, colors=c)[0]
        r = (yt - I).detach(); (I * r).sum().backward()
        return I.detach(), r, c.grad[it_, 0, :].clone()
    I, r, sg = fwd_bwd(); p_ = sg.clone(); gam = float((sg * sg).sum()); hist = [float(r.abs().max())]
    for _ in range(BORDER_IT):
        if hist[-1] * 255 < .02 or gam <= 1e-30: break
        t = .05 / (S.C0 * float(p_.abs().max()))
        c = col.clone(); c[it_, 0, :] += t * p_
        with torch.no_grad(): q = (asm.render(sc.c0, sc.k0, S.W0, S.H0, colors=c)[0] - I) / t
        del c
        col[it_, 0, :] += gam / float((q * q).sum().clamp_min(1e-30)) * p_; del q
        I, r, sg = fwd_bwd(); gn = float((sg * sg).sum()); p_ = sg + (gn / gam) * p_; gam = gn; hist.append(float(r.abs().max()))
    res = col[it_, 0, :].cpu().numpy(); del col, I, r, sg, p_; torch.cuda.empty_cache()
    return res, hist


def anchor_raw(asm):
    with torch.no_grad(): return asm.render(sc.c0, sc.k0, S.W0, S.H0)[0].cpu().numpy()


torch.backends.cuda.matmul.allow_tf32 = False
views = [0, 45, 90, 135, 180, -135, -90, -45]
vcams = [view_cam(a, PITCH_EVAL) for a in views]
with torch.inference_mode():
    vbefore = [S.u8(cl.render(cc, sc.kf, S.FW, S.FH)[0]) for cc in vcams]
vwall = [seg(b, target) for b in vbefore]
prevs = [Path(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 and sys.argv[4] else []
if MODE == 'obj':
    obj_stats = dict(by=INST_BY, voxel_components=int(nV), sam_instances=int(nS), pieces=int(npc), voxel=round(vox_, 4),
                     ref_piece=int(refp), ref_rows=int(pc_row[refp]), ref_seen=int(pc_see[refp]), ref_size=round(diamR, 3), tol_fit=round(tol_fit, 4),
                     proposals=n_prop[0], proposals_fit=n_prop[1], dangling_rows=int(n_dang), settle=SETTLE, fit=FITF, fit_before_settle=FIT0, placements=int(nplc), upright=FAM.count('up'), six_dof=FAM.count('6d'),
                     yaw=yaw_, instances=int(ninst), ref=0, rows=cnt_row.tolist(), seen=cnt_see.tolist(),
                     own=[dict(rows=o_['rows'], seen=o_['seen'], facets=len(o_['fac'])) for o_ in own],
                     src=src, sink=sink, tiles=len(TILES), tile_w=int(Wtile), facets=len(ofac), thr=round(thr_o, 4),
                     rows_in_no_instance=int((lab < 0).sum()), inst_albedo_rule=INST_ALB, inst_albedo=None if INST_L is None else np.round(INST_L, 4).tolist(),
                     same_material=None if INST_SAME is None else int(INST_SAME.sum()))
else: obj_stats = None
stats = dict(scene=name, target=target, ver=VER, chart=MODE, chart_gate=gate, obj=obj_stats, eval_pitch=PITCH_EVAL, facets=[dict(rows=f_['rows'], n_up=round(float(np.dot(f_['n'], up)), 4), W=f_['W'], H=f_['H']) for f_ in facets], albedo=ALBEDO, sig_sh=str(SIG_SH), modes=[dict(a=np.round(a, 4).tolist(), mass=round(float(m), 4)) for a, m in zip(MODE_A, MODE_MASS)], albedo_regions=reg_info, equi=EQUI, wall_rows=int(wall.sum()), plane_rows=int(len(rows)), planes=len(planes),
             texel=tex, strip=[H_TEX, Wst], tau_att=ATT_TAU, ell=ELL, lib=LIB_MAX, p=P_SZ, iters=ITERS, scales=SCALES,
             prevs=[str(x) for x in prevs], jobs={})


ISS = 3                                   # 理想渲染按 3 x 3 超采样再平均：远处纹理被缩小时不混叠，和光栅化一个像素内取平均是同一回事


def tex_view(cc, k, w, h, tex_np, s_, ss=ISS):
    """补全纹理（底色）不经过高斯、直接按图卡画到一个全景中心的相机里：图卡是中心投影，每条视线对应一个 texel。返回 (底色 h x w x 3, 在图卡上)"""
    vv, uu = np.mgrid[0:h * ss, 0:w * ss]
    ray = np.stack([((uu + .5) / ss - k[0, 2]) / k[0, 0], ((vv + .5) / ss - k[1, 2]) / k[1, 1], np.ones(uu.shape)], -1).reshape(-1, 3); del vv, uu
    if MODE == 'obj':
        # 物体图卡是正交投影，不是从全景中心的中心投影：视线上的点要先落到表面上（渲染深度），再查图卡。
        # （v18 第一版这里直接拿视线上深度为 1 的点去查，画出来的"理想渲染"是错位的碎面，当时的 psnr_ideal / hf_ideal 不可信）
        with torch.inference_mode():
            o_, al_ = cl.render(cc, k, w, h, depth=True)
            Dz = np.repeat(np.repeat(o_[..., 3].float().cpu().numpy(), ss, 0), ss, 1).reshape(-1, 1)
            av_ = np.repeat(np.repeat((al_ > .5).cpu().numpy(), ss, 0), ss, 1).reshape(-1); del o_, al_
        ray = ray * np.maximum(Dz, 1e-6); del Dz
    cx_, cy_, ok_ = chart(cc[:3, 3] + np.matmul(ray, cc[:3, :3].T), check=False); del ray
    if MODE == 'obj': ok_ = ok_ & av_
    A = np.stack([ndimage.map_coordinates(tex_np[..., c], [cy_ * s_ - .5, cx_ * s_ - .5], order=1, mode='nearest') for c in range(3)], -1)
    return A.reshape(h, ss, w, ss, 3).mean((1, 3)).astype(np.float32), ok_.reshape(h, ss, w, ss).all((1, 3))


def ideal_view(cc, tex_np, s_, ref):
    """明暗取 ref（实际渲染）的低频：和实际渲染的差别只剩"写回高斯"这一环丢掉的细节。"""
    A, okI = tex_view(cc, sc.kf, S.FW, S.FH, tex_np, s_); A = A * 255.
    G = lambda I: ndimage.gaussian_filter(I, (6, 6, 0))
    return np.clip(A * (G(ref.astype(np.float32)) + 1.) / (G(A) + 1.), 0, 255), okI


# v17：写回 = 渲染算子在零空间子点上的伪逆。把纹理"点采样"到子点再渲染 = 纹理被（子点 + 光栅化的抗混叠核）模糊一次；
# 服务端的主视角贴片是解出来的（渲染 = 编辑图），所以同样的渲染器下它清楚得多。这里对零空间子点做同一件事：
#   min_a  sum_v | A_v c(a) - T_v |^2 ,   T_v(p) = Base_v(p) + (a_tex(p) + EPS) * Sh_v(p)
# v 取遍全景中心的一组相机（主视角的角分辨率），a_tex(p) = 这条视线对应的 texel，Sh_v = 子点明暗的渲染，Base_v = 其余高斯。
# 未知数都是零空间的行（对主视角图像权重为 0），所以主视角渲染不受影响。CGLS 从点采样的解出发，迭代数 = 正则化。
SOLVE = os.environ.get('WALL_SOLVE', 'auto'); SOLVE = ({'plane': 50, 'obj': 5}.get(MODE, 0)) if SOLVE == 'auto' else int(SOLVE)
# auto：平面图卡解 50 轮，墙面不解（与 v16 相同），物体图卡解 5 轮。
# 画廊地板 0/20/50 轮：留出视角对理想渲染 PSNR 28.60/29.85/30.13 dB -> 平面取 50。
# 阅览室椅子 0/5/50 轮：PSNR 22.54/24.03/24.07 dB，底色截断 -/0.26%/8.87%，补全区高频/理想 1.17/1.62/2.30 ->
# 物体是薄壳，同一条视线上叠着好几层子点，层间怎么分是渲染算子的零方向；轮数越多 CGLS 越往这些方向跑，
# 解出来的底色冲出 [0,1] 被截断，渲染成暗红麻点。5 轮已经拿到全部 PSNR 收益，截断可忽略。


def solve_cams():
    cs = []
    for p_ in (-75, -45, -15, 15, 45, 75):
        for a_ in range(0, 360, 45 if abs(p_) < 60 else 90): cs.append(view_cam(a_ + (22.5 if abs(p_) == 45 else 0.), float(p_)))
    return cs


def writeback_solve(asm, nC, a_init, sh_c, ds_c, tex_np, s_, iters):
    """asm 的最后 nC 行是待解的子点；a_init (nC,3) 点采样的底色；sh_c (nC,3) 每个子点的明暗；ds_c (nC,K-1) 或 None 视角相关明暗。
    返回 (解出的底色 numpy, 每轮残差 RMS /255, 用到的相机数)"""
    t_ = lambda v_: torch.as_tensor(np.ascontiguousarray(v_), dtype=torch.float32, device=DEV)
    base = asm.col[:asm.N - nC]; sh_t = t_(sh_c); ds_t = None if ds_c is None else t_(ds_c)

    def cols(a):
        dcv = (sh_t * (a + EPS) - EPS - .5) / S.C0
        blk = dcv[:, None, :] if ds_t is None else torch.cat([dcv[:, None, :], ds_t[:, :, None] * (a + EPS)[:, None, :]], 1)
        return torch.cat([base, blk], 0)

    def ren(cc, a): return asm.render(cc, sc.k0, S.W0, S.H0, colors=cols(a))[0]
    a = t_(a_init); views = []
    with torch.no_grad():
        c1 = torch.full_like(a, .25); c2 = torch.full_like(a, .75)
        for cc in solve_cams():
            I1 = ren(cc, c1); Sh = (ren(cc, c2) - I1) / .5
            if float((Sh.mean(-1) > .02).float().mean()) < .003: continue
            A_, ok_ = tex_view(cc, sc.k0, S.W0, S.H0, tex_np, s_, ss=2)
            m = torch.as_tensor(ok_, device=DEV)[..., None].float()
            Tg = (I1 - (.25 + EPS) * Sh) + (t_(A_) + EPS) * Sh
            views.append([cc, Tg, m, (m * (Tg - ren(cc, a)))])            # residual r_v at the start
        del c1, c2
    npx = sum(float(v[2].sum()) * 3 for v in views)
    rms = lambda: 255. * math.sqrt(sum(float((v[3] ** 2).sum()) for v in views) / max(npx, 1.))

    def At(rs):                                   # sum_v A_v^T r_v
        g = torch.zeros_like(a)
        for (cc, _, m, _), r in zip(views, rs):
            av = a.detach().clone().requires_grad_(True)
            (ren(cc, av) * r).sum().backward(); g += av.grad; del av
        return g
    hist = [rms()]
    sg = At([v[3] for v in views]); p_ = sg.clone(); gam = float((sg * sg).sum())
    for _ in range(iters):
        if gam <= 1e-30: break
        t = .05 / max(float(p_.abs().max()), 1e-30)
        with torch.no_grad():
            qs = [v[2] * (ren(v[0], a + t * p_) - ren(v[0], a)) / t for v in views]
            al = gam / max(sum(float((q * q).sum()) for q in qs), 1e-30)
            a += al * p_
            for v, q in zip(views, qs): v[3] -= al * q
            del qs
        sg = At([v[3] for v in views]); gn = float((sg * sg).sum()); p_ = sg + (gn / gam) * p_; gam = gn; hist.append(rms())
    out_ = a.clamp(0, 1).cpu().numpy(); nv = len(views); del views, a, sg, p_, base; torch.cuda.empty_cache()
    return out_, [round(h_, 3) for h_ in hist], nv


def hf(im, msk):                        # mean |Laplacian| of grey on a mask: sharpness of what is drawn there
    if im is None or msk.sum() < 500: return None
    return round(float(np.abs(ndimage.laplace(im.astype(np.float32).mean(-1)))[msk].mean()), 3)


def lap_ratio(Fp, Ft, mp, mt=None):
    mt = mp if mt is None else mt; o = {}
    for sg in (1, 2, 4):
        a = np.abs(ndimage.gaussian_laplace(Fp.mean(-1).astype(np.float32), sg))[mp].mean()
        b = np.abs(ndimage.gaussian_laplace(Ft.mean(-1).astype(np.float32), sg))[mt].mean()
        o['s%d' % sg] = round(float(a / max(b, 1e-9)), 3)
    return o


def swd(A, mA, B, mB, seed=0, n=3000, k=7, nproj=64):
    """sliced Wasserstein distance between the k x k patch distributions of A on mA and B on mB (linear RGB)"""
    rs = np.random.RandomState(seed); r = k // 2

    def pts(I, m):
        ys, xs = np.nonzero(m)
        if len(ys) == 0: return None
        sel = rs.choice(len(ys), min(n, len(ys)), replace=False)
        ys = np.clip(ys[sel], r, I.shape[0] - 1 - r); xs = np.clip(xs[sel], r, I.shape[1] - 1 - r)
        return np.stack([I[y - r:y + r + 1, x - r:x + r + 1].reshape(-1) for y, x in zip(ys, xs)])
    PA, PB = pts(A, mA), pts(B, mB)
    if PA is None or PB is None: return None
    pr = rs.randn(PA.shape[1], nproj); pr /= np.linalg.norm(pr, axis=0, keepdims=True)
    qs = np.linspace(.005, .995, 200)
    qa = np.quantile(np.matmul(PA, pr), qs, axis=0); qb = np.quantile(np.matmul(PB, pr), qs, axis=0)
    return round(float(np.sqrt(np.mean((qa - qb) ** 2))), 5)


HOLD_W = int(os.environ.get('WALL_HOLD_W', '320'))
VARIANTS = [('mean (K only = v3 harmonic family)', None, False, 'none'),
            ('hard cond + block (v6 patch EM)', 0., True, 'block'),
            ('transport uncond', 'T', False, ''),
            ('transport cond (v11)', 'T', True, '')]          # the name is kept so that the statistics stay comparable


def pool_np(I, m, s_):
    h, w = I.shape[0] // s_ * s_, I.shape[1] // s_ * s_
    return I[:h, :w].reshape(h // s_, s_, w // s_, s_, -1).mean((1, 3)), m[:h, :w].reshape(h // s_, s_, w // s_, s_).all((1, 3))


def holdout(Lk, kdir, libm, j):
    """留出检验：在观测最多的平面上藏起一条已编辑带，用其余部分补全，与被藏的真值比"""
    p = planes[j]; a, b = p['off'], p['off'] + p['W']; sl = slice(a, b)
    lm = libm[:, sl]; BW = min(HOLD_W, p['W'] // 3)
    cs = np.concatenate([[0], np.cumsum(lm.sum(0))]); x0 = int(np.argmax(cs[BW:] - cs[:-BW]))
    band = np.zeros_like(lm); band[:, x0:x0 + BW] = True
    ev = ndimage.binary_erosion(lm & band, iterations=4)
    kd = kdir[:, sl] & ~band
    lb = lm & ~ndimage.binary_dilation(band, iterations=P_SZ)
    M = torch.as_tensor(present[:, sl] & ~kd, device=DEV)
    EXl = EX_t[:, a:b - 1].contiguous(); EYl = EY_t[:, a:b].contiguous()
    Lsl = T(Lk[:, sl]); truth = np.clip(np.exp(Lk[:, sl]) - EPS, 0, 1)
    kd_t = torch.as_tensor(kd, device=DEV); lb_t = torch.as_tensor(lb, device=DEV)
    need_t = torch.as_tensor(present[:, sl] & ~kd, device=DEV)
    out = dict(plane=j, band=[x0, BW], eval_texels=int(ev.sum()), lib_texels=int(lb.sum()),
               swd_floor_truth_vs_rest=swd(truth, ev, truth, lb, 1),
               swd4_floor=swd(*pool_np(truth, ev, 4), *pool_np(truth, lb, 4), 1), variants={})
    for nm, tau_, cond_on, final in VARIANTS:
        t1 = time.time()
        info = None; res = None
        if tau_ is None: g = mean_g(Lsl, lb_t, p['W'])
        elif tau_ == 'T':
            g, info, res = transport(Lsl, kd_t if cond_on else torch.zeros_like(kd_t), Lsl, lb_t, [(0, p['W'])], need_t, 777,
                                     Phi=PHI_t[:, :, sl].contiguous(), wall=present_t[:, sl].contiguous(), hprior=[p['steep']],
                                     resmap=RES_t[:, sl].contiguous(), xloc=XLOC_t[sl].contiguous() if OBJM else None)
        else: g, _ = synth(Lsl, lb_t, p['W'], tau_, 777, (Lsl, kd_t) if cond_on else None, final)
        if g is None: continue
        Dif0 = torch.where(kd_t[None], Lsl - g, torch.zeros_like(g))
        u, nit, rres = screened(Dif0, M, ELL, EX=EXl, EY=EYl, R=res)
        Pp = np.clip(np.exp(to_np(u + g)) - EPS, 0, 1)
        mse = float(np.mean((Pp[ev] - truth[ev]) ** 2))
        out['variants'][nm] = dict(psnr=round(-10 * math.log10(max(mse, 1e-12)), 2), swd=swd(Pp, ev, truth, ev, 2),
                                   swd4=swd(*pool_np(Pp, ev, 4), *pool_np(truth, ev, 4), 2), info=info,
                                   log_ratio=lap_ratio(Pp, truth, ev),
                                   mean_diff=np.round(Pp[ev].mean(0) - truth[ev].mean(0), 4).tolist(),
                                   cg=[nit, round(rres, 7)], secs=round(time.time() - t1, 1))
        Image.fromarray(strip_img(np.where(present[:, sl, None], Pp, .15))[:, max(0, x0 - 400):x0 + BW + 400]).save(
            out_dir_hold / f'{cur_jid}_留出_{len(out["variants"])}.jpg', quality=90)
        del g, u, Dif0
    Image.fromarray(strip_img(np.where(present[:, sl, None], truth, .15))[:, max(0, x0 - 400):x0 + BW + 400]).save(
        out_dir_hold / f'{cur_jid}_留出_0真值.jpg', quality=90)
    torch.cuda.empty_cache()
    return out


out_dir_hold = out / '留出'; out_dir_hold.mkdir(exist_ok=True)
for jid in jids:
    tj = time.time(); cur_jid = jid
    st = json.loads((S.JOBS / jid / '作业.json').read_text())
    emo = st['found'][0]['emotion']; patches = S.load_state(sc, jid)
    log('== job', jid, st['text'], st.get('planner'), '|', st['found'][0]['change'])
    with torch.inference_mode():
        jc = S.StateCloud(sc, patches)
        aft = jc.render(sc.c0, sc.k0, S.W0, S.H0)[0].clamp(0, 1).cpu().numpy()
    bef = sc.before.clamp(0, 1).cpu().numpy()
    emap = np.load(S.JOBS / jid / '情感图.npz')['m']
    # ------------------------------------------------------------ 值域：主视角看得见的全部墙面 texel（未编辑处比值≈1）
    # 掩码在主视角图像上先收 1 个像素（图卡比主视角细的地方，2 个 texel 不到 1 个像素）
    edited = ndimage.binary_erosion(emap != -1, iterations=1)[qi0, ui0]
    seen0 = vis0 & present
    # 值域 = 主视角看得见且被二维编辑改过的 texel，向内收 2 个 texel（画框边缘、掩码边缘的混合像素不可信，归入零空间；
    # 那些行在主视角视锥内，本来就不写回）
    kdir = ndimage.binary_erosion(seen0 & edited, iterations=2)
    # y = 编辑后的底色 = c' / s，s = 原图在该像素的明暗（原颜色 / 它所在那片的底色）；主视角图像上算好再双线性取到 texel
    alb_img = (aft + EPS) / np.clip(shade_of(bef.astype(np.float64)) / (1. if LIMG0 is None else LIMG0), .05, 20.) - EPS
    Pc = np.where(kdir[..., None], np.clip(bilin(alb_img, u0f, q0f), 0, 1), .5).astype(np.float32)
    LROW_J = LROW; gamut_info = None
    if INST_L is not None and INST_GAMUT and len(AVQ) >= 50:
        a_hi = float(np.quantile(np.clip(alb_img[AVQ, AVU].max(-1), 0, 1), .95))
        Lj = np.where(INST_SEEN, INST_L, np.maximum(INST_L, INST_S90 * a_hi))
        _ir = INST_ROW[rows]; LROW_J = LROW.copy(); LROW_J[rows] = np.where(_ir >= 0, Lj[np.maximum(_ir, 0)], LROW[rows])
        gamut_info = dict(albedo_q95=round(a_hi, 3), raised=int((Lj > INST_L + 1e-9).sum()), unseen=int((~INST_SEEN).sum()),
                          level=np.round(Lj, 3).tolist()[:60])
        log('gamut rule on the instance levels:', json.dumps(gamut_info)); del _ir
    LkF = None
    if SS > 1:                                          # 内容图卡上的 y：同一张主视角图像，在细 texel 中心取
        with torch.no_grad():
            alb_t = torch.as_tensor(np.ascontiguousarray(alb_img.transpose(2, 0, 1)), dtype=torch.float32, device=DEV)
            LkF = torch.log(F.grid_sample(alb_t[None], UVF[None], mode='bilinear', padding_mode='border', align_corners=False)[0].clamp(0, 1) + EPS); del alb_t
    del alb_img
    Lk = np.log(Pc + EPS)
    libm = kdir & edited & fine0                        # 材质规律只从已编辑、主视角分辨得清的 texel 学
    # 库里的针孔（没有高斯中心落到的 texel）用最近的库 texel 填上，只用于取邻域
    fillm = ndimage.binary_closing(libm, iterations=5) & ~libm & ~present
    if fillm.any():
        _, (iyl, ixl) = ndimage.distance_transform_edt(~libm, return_indices=True)
        Lk[fillm] = Lk[iyl[fillm], ixl[fillm]]; del iyl, ixl
    libf = libm | fillm
    lib_cnt = [int(libm[:, p['off']:p['off'] + p['W']].sum()) for p in planes]
    Lk_t = T(Lk); lib_t = torch.as_tensor(libf, device=DEV)
    if libm.sum() < KNOWN_MIN:
        log('the range is too small (%d library texels < %d); skipping job' % (int(libm.sum()), KNOWN_MIN)); continue
    jmap = int(np.argmax(lib_cnt))
    _rl = RESMAP[libm]; _rn = RESMAP[present & ~kdir]
    res_acc = dict(lib_q10_q50_q90=np.round(np.percentile(_rl, [10, 50, 90]), 2).tolist(), null_q10_q50_q90=np.round(np.percentile(_rn, [10, 50, 90]), 2).tolist(),
                   null_frac_finer_than_lib_q10=round(float((_rn < np.percentile(_rl, 10)).mean()), 4),
                   null_frac_over_1_octave_finer=round(float((_rn < np.percentile(_rl, 10) - 1).mean()), 4)) if len(_rn) else {}
    log('resolution account (log2 of the pixel footprint in texels; viewer at the pano centre with the anchor resolution):', json.dumps(res_acc)); del _rl, _rn
    log('range: %.1f%% of wall texels (anchor sees %.1f%%); library %.1f%% (+%d pinhole texels); per segment %s'
        % (100 * kdir.sum() / present.sum(), 100 * seen0.sum() / present.sum(),
           100 * libm.sum() / present.sum(), int(fillm.sum()), [(k, c) for k, c in enumerate(lib_cnt) if c]))
    Image.fromarray(strip_img(np.where(present[..., None], Pc, .15))).save(out / f'{jid}_条带_已知.jpg', quality=90)
    Phi_np, CLS, corr = correspondence(libm, Pc)
    PHI_t = T(Phi_np); present_t = torch.as_tensor(present, device=DEV)
    log('correspondence (range regions -> edit classes by a two-sample test on the edited content; null regions -> class):', json.dumps(corr))
    if corr['n_classes'] > 1:
        _cc = np.stack([np.median(Pc[libm & (CLS == k)], 0) if (libm & (CLS == k)).any() else np.full(3, .5) for k in range(corr['n_classes'])])
        Image.fromarray(strip_img(np.where(present[..., None], _cc[CLS], .15))).save(out / f'{jid}_条带_对应类.jpg', quality=90)
    ho = holdout(Lk, kdir, libf, jmap)
    log('HOLDOUT', json.dumps(ho, ensure_ascii=False))

    # ------------------------------------------------------------ g：零空间里的条件样本
    tg = time.time()
    kdir_t = torch.as_tensor(kdir, device=DEV); need_t = torch.as_tensor(present & ~kdir, device=DEV)
    DBG = [] if os.environ.get('WALL_DBG') else None
    g, used, res1 = transport(Lk_t, kdir_t, Lk_t, lib_t, [(p['off'], p['W']) for p in planes], need_t, 1234, Phi=PHI_t, wall=present_t, hprior=[p['steep'] for p in planes])
    if DBG: (out / f'{jid}_块来源.json').write_text(json.dumps(DBG[0]))
    DBG = None
    bk1 = LAST_BLOCKS if g is not None else None
    if g is None:
        # 值域里连一个最小邻域都放不下：没有材质规律可搬，零空间只能取条件均值（K 负责从值域边界平滑过渡）
        log('no library window fits the range: conditional mean + K only')
        g = mean_g(Lk_t, lib_t, Wst); used = dict(fallback='mean', B=0); res1 = None
    Lg = to_np(g); del g; torch.cuda.empty_cache()
    log('g transported in %.1fs: %s' % (time.time() - tg, json.dumps(used)))
    g2, _, res2 = transport(Lk_t, kdir_t, Lk_t, lib_t, [(p['off'], p['W']) for p in planes], need_t, 4321, Phi=PHI_t, wall=present_t, hprior=[p['steep'] for p in planes])
    if g2 is None: g2 = mean_g(Lk_t, lib_t, Wst); res2 = None
    Lg2 = to_np(g2); del g2; torch.cuda.empty_cache()
    Image.fromarray(strip_img(np.where(present[..., None], np.exp(Lg) - EPS, .15))).save(out / f'{jid}_条带_g样本.jpg', quality=90)

    # ------------------------------------------------------------ rho = g + K(y - g|V)
    Dif0 = np.where(kdir[..., None], Lk - Lg, 0).astype(np.float32)
    Mun = present & ~kdir
    u_, nit, rres = screened(T(Dif0), torch.as_tensor(Mun, device=DEV), ELL, R=res1); del res1
    PfF = None
    if SS > 1 and bk1 is not None:
        # 细图卡上的 rho：块内容 = 主视角的细采样（同一批块、同一个窗）；缝的梯度修正和 K 的低频修正在结构图卡上解出，双线性放大后加上
        with torch.no_grad():
            numF, denF = assemble_fine(bk1, LkF, SS)
            upc = lambda t_: F.interpolate(t_[None], scale_factor=SS, mode='bilinear', align_corners=False)[0]
            gF = torch.where((denF > 0)[None], numF / denF.clamp_min(1e-12)[None], upc(T(Lg))); del numF, denF
            LfF = gF + upc(u_); del gF
            kF = F.interpolate(kdir_t[None, None].float(), scale_factor=SS, mode='nearest')[0, 0] > .5
            PfF = (torch.exp(torch.where(kF[None], LkF, LfF)) - EPS).clamp(0, 1); del LfF, kF
    del LkF
    Lf = to_np(u_) + Lg; del u_
    Pf = np.clip(np.exp(Lf) - EPS, 0, 1).astype(np.float32); del Lf
    Image.fromarray(strip_img(np.where(present[..., None], Pf, .15))).save(out / f'{jid}_条带_rho.jpg', quality=90)
    Py = np.clip(np.exp(Lk) - EPS, 0, 1)
    dist = ndimage.distance_transform_edt(~kdir)
    Kc = ndimage.binary_erosion(libm, iterations=4)
    gy = {sg: np.abs(ndimage.gaussian_laplace(Py.mean(-1), sg))[Kc].mean() for sg in (1, 2, 4)}
    gf = {sg: np.abs(ndimage.gaussian_laplace(Pf.mean(-1), sg)) for sg in (1, 2, 4)}
    rings = {}
    for lo, hi in [(1, 8), (8, 32), (32, 96), (96, 1e9)]:
        m = present & (dist >= lo) & (dist < hi) & ~ndimage.binary_dilation(~present, iterations=3)
        if m.sum() < 500: continue
        rings['%d-%s' % (lo, 'inf' if hi > 1e8 else int(hi))] = dict(
            n=int(m.sum()), mean_minus_lib=np.round(Pf[m].mean(0) - Py[Kc].mean(0), 4).tolist(),
            log_ratio={'s%d' % sg: round(float(gf[sg][m].mean() / max(gy[sg], 1e-9)), 3) for sg in (1, 2, 4)})
    far = present & (dist >= 96) & ~ndimage.binary_dilation(~present, iterations=3)
    if far.sum() > 500:
        shuf = Pf.mean(-1).copy(); v = shuf[far]; np.random.RandomState(0).shuffle(v); shuf[far] = v
        rings['shuffled_far_noise_ref_s1'] = round(float(np.abs(ndimage.gaussian_laplace(shuf, 1))[far].mean() / gy[1]), 3)
    log('K: %d CG iters, rel residual %.1e; rings %s' % (nit, rres, json.dumps(rings)))
    Pfull = Pf[iyp, ixp]
    PfullF = None
    if PfF is not None:
        with torch.no_grad():
            prF = F.interpolate(present_t[None, None].float(), scale_factor=SS, mode='nearest')[0, 0] > .5
            PfullF = torch.where(prF[None], PfF, F.interpolate(T(Pfull)[None], scale_factor=SS, mode='nearest')[0]).permute(1, 2, 0).cpu().numpy(); del PfF, prF
        torch.cuda.empty_cache()
        Image.fromarray(strip_img(PfullF)).save(out / f'{jid}_条带_rho_细.jpg', quality=88)
        # 自检：细图卡按 SS 平均回结构图卡，应当和结构图卡上的 rho 一致（差别只来自主视角采样的混叠）
        _pd = np.abs(PfullF.reshape(H_TEX, SS, Wst, SS, 3).mean((1, 3)) - Pfull)[present & ~kdir]
        log('content chart %d x %d; pooled back to the structure chart: mean |diff| %.4f, q99 %.4f' % (H_TEX * SS, Wst * SS, float(_pd.mean()), float(np.percentile(_pd, 99)))); del _pd
    TEXS = PfullF if PfullF is not None else Pfull; TS = SS if PfullF is not None else 1
    u2, _, _ = screened(T(np.where(kdir[..., None], Lk - Lg2, 0).astype(np.float32)), torch.as_tensor(Mun, device=DEV), ELL, R=res2); del res2
    Pf2 = np.clip(np.exp(to_np(u2) + Lg2) - EPS, 0, 1).astype(np.float32); del u2, Lg2
    nul = present & ~kdir & ~ndimage.binary_dilation(~present, iterations=3)
    g2s = {sg: float(np.abs(ndimage.gaussian_laplace(Pf2.mean(-1), sg))[nul].mean()) for sg in (1, 2, 4)}
    two = dict(range_max_abs_diff=round(float(np.abs(Pf2 - Pf)[kdir].max()), 6),
               null_mean_abs_diff=round(float(np.abs(Pf2 - Pf)[nul].mean()), 4),
               null_frac_changed=round(float((np.abs(Pf2 - Pf)[nul].max(-1) > 8 / 255.).mean()), 4),
               sharpness_ratio_2_over_1={'s%d' % sg: round(g2s[sg] / max(float(gf[sg][nul].mean()), 1e-9), 3) for sg in (1, 2, 4)})
    Image.fromarray(strip_img(np.where(present[..., None], Pf2, .15))).save(out / f'{jid}_条带_rho_第二个样本.jpg', quality=90)
    log('two samples of the null space:', json.dumps(two)); del Pf2

    # ------------------------------------------------------------ write back: rows the anchor does not see, split in plane
    PR = np.unique(np.concatenate([sc.E0[p['rows']] for p in patches])) if patches else np.zeros(0, np.int64)
    # 主视角视锥内（含 3 sigma 余量）的行一律不动：主视角渲染严格不变。评测相机都在全景中心，视锥内被挡住的行本来也看不到。
    va = np.matmul(X[rows] - sc.c0[:3, 3], sc.c0[:3, :3]); za = va[:, 2]; zz = np.maximum(za, 1e-6)
    ua = va[:, 0] / zz * sc.k0[0, 0] + sc.k0[0, 2]; qa_ = va[:, 1] / zz * sc.k0[1, 1] + sc.k0[1, 2]
    # 渲染器把高斯线性化投影：屏幕半径 = 3 sigma * f/z * sqrt(1 + tx^2 + ty^2)，其中 tx, ty 被夹在 1.3 倍视场正切内。
    # 子点都落在父高斯 3 sigma 内，所以用 4 sigma 的父半径做余量；中心在近平面之后的高斯渲染器直接剔除。
    smax = cl.scl[rows].max(1); lx = 1.3 * .5 * S.W0 / sc.k0[0, 0]; ly = 1.3 * .5 * S.H0 / sc.k0[1, 1]
    pf = np.sqrt(1. + np.minimum(np.abs(va[:, 0] / zz), lx) ** 2 + np.minimum(np.abs(va[:, 1] / zz), ly) ** 2)
    mpx = 4. * smax * sc.k0[0, 0] / zz * pf + 2.
    vis_f = rows[(za > .005) & (ua > -mpx) & (ua < S.W0 + mpx) & (qa_ > -mpx) & (qa_ < S.H0 + mpx)]
    n_rev = 0; ex_log = []
    if NULLROWS == 'exact':
        # 值域 / 零空间按算子本身划分：在"只有主视角编辑"的那份云里，对主视角图像权重恰为 0 的行可以改，其余一律不动
        jb0 = Assembled(patches); w0 = anchor_weights(jb0); ab0 = anchor_raw(jb0)
        keep0 = np.ones(cl.N, bool)
        for p_ in patches: keep0[sc.E0[p_['rows']]] = False
        cand = np.setdiff1d(rows, PR); vis_r = cand[w0[(np.cumsum(keep0) - 1)[cand]] > 0]; del jb0, w0, keep0
    else: vis_r = vis_f
    R = np.setdiff1d(np.setdiff1d(rows, PR), vis_r)
    fr = child_frames(R)
    do_bd = BORDER == 'project' and NULLROWS == 'exact'
    posr = np.full(cl.N, -1, np.int64); posr[rows] = np.arange(len(rows))
    strad = (za <= .005) | (ua < mpx) | (ua > S.W0 - mpx) | (qa_ < mpx) | (qa_ > S.H0 - mpx)       # 足迹盒子跨出画框
    Bd = vis_r[strad[posr[vis_r]]] if do_bd else np.zeros(0, np.int64)
    frB = child_frames(Bd) if len(Bd) else None
    for tgt in (K_LADDER if ANG_ON else LADDER):
        n = child_counts(fr, tgt)
        if n.prod(1).sum() + (child_counts(frB, tgt).prod(1).sum() if frB is not None else 0) <= CHILD_BUDGET: break
    del frB
    ch = wall_children(R, fr, n); del fr
    if NULLROWS == 'exact':
        # 子点不恰好等于父高斯（深度次序、尾部都略有不同）：对子点再核验一次，仍有权重的子点连同它的父行整行退回原样
        # 再按定义核验：主视角图像必须逐像素不变。让某个像素"终止"的那个高斯不参与累加（权重为 0），但把它换成子点后，
        # 排在它后面的高斯会多露出一点 —— 权重查不出来，只能看图像。仍有差别的像素，盖住它的子点连同父行退回；反复到干净为止。
        for _it in range(8):
            jt = Assembled(patches, R, ch, np.zeros((len(ch['par']), 3), np.float32))
            wc = anchor_weights(jt)[-len(ch['par']):]; dimg = np.abs(anchor_raw(jt) - ab0).max(-1); del jt
            badp = np.zeros(len(R), bool); badp[ch['par'][wc > 0]] = True; nb1 = int(badp.sum())
            dpx = dimg > EXACT_TOL
            if dpx.any():
                vc = np.matmul(ch['means'] - sc.c0[:3, 3], sc.c0[:3, :3]); zc = np.maximum(vc[:, 2], 1e-6)
                uc = vc[:, 0] / zc * sc.k0[0, 0] + sc.k0[0, 2]; qc_ = vc[:, 1] / zc * sc.k0[1, 1] + sc.k0[1, 2]
                pfc = np.sqrt(1. + np.minimum(np.abs(vc[:, 0] / zc), lx) ** 2 + np.minimum(np.abs(vc[:, 1] / zc), ly) ** 2)
                rc = 4. * ch['scales'].max(1) * sc.k0[0, 0] / zc * pfc + 2.
                ucl = np.clip(uc, 0, S.W0 - 1); qcl = np.clip(qc_, 0, S.H0 - 1)
                dtp = ndimage.distance_transform_edt(~dpx)
                near = (vc[:, 2] > .005) & (np.hypot(uc - ucl, qc_ - qcl) <= rc) & (dtp[qcl.astype(np.int64), ucl.astype(np.int64)] <= rc)
                badp[ch['par'][near]] = True; del vc, zc, uc, qc_, pfc, rc, ucl, qcl, dtp, near
            ex_log.append([int(dpx.sum()), float(dimg.max()), nb1, int(badp.sum())])
            if not badp.any(): break
            keepc = ~badp[ch['par']]; newi = np.cumsum(~badp) - 1
            ch = {k_: (newi[v_[keepc]] if k_ == 'par' else v_[keepc]) for k_, v_ in ch.items()}
            vis_r = np.concatenate([vis_r, R[badp]]); R = R[~badp]; n_rev += int(badp.sum())
        torch.cuda.empty_cache()
        log('exactness check per round [anchor pixels that differ, max diff, parents with weighted children, parents reverted]:', json.dumps(ex_log))
    log('null rows (%s): %d writable, %d kept (frustum rule would keep %d); %d rows reverted after the child check' % (
        NULLROWS, len(R), len(vis_r), len(np.setdiff1d(vis_f, PR)), n_rev))
    nB = 0; nR0 = len(R); nC0 = len(ch['par']); patch_fix = None; bd = None
    if do_bd:
        Bd = vis_r[strad[posr[vis_r]]]
        if len(Bd):
            chB = split_rows(Bd, tgt); nB = len(chB['par'])
            ch = cat_children(ch, chB, nR0); R = np.concatenate([R, Bd]); del chB
    del posr, strad
    cp = ch['means']; prow = R[ch['par']]
    cx, cy, okc = chart(cp, check=False, inst=INST_ROW[prow]) if MODE == 'obj' else chart(cp, check=False)
    cx[~okc] = rxN[prow[~okc]]; cy[~okc] = ryN[prow[~okc]]
    anew = np.stack([ndimage.map_coordinates(TEXS[..., c], [cy * TS - .5, cx * TS - .5], order=1, mode='nearest')
                     for c in range(3)], -1)
    sh_R = np.clip(shade_of(base0[R].astype(np.float64)) / LROW_J[R][:, None], .02, 1e3)           # every parent row keeps its own shading (glow rows are >> 1)
    cnew = np.clip(sh_R[ch['par']] * (anew + EPS) - EPS, 0, 1e3)
    assert np.isfinite(cnew).all()
    rest = None
    if cl.col.shape[1] > 1:                    # 视角相关的那部分颜色也是 明暗 x 底色：s(v) = (c(v) . abar) / (abar . abar)
        aR = np.maximum(abar_of(np.maximum(base0[R].astype(np.float64), 0.)), 0.) + EPS
        rR = cl.col[torch.as_tensor(R, device=DEV), 1:, :].cpu().numpy().astype(np.float64)
        ds = (rR * aR[:, None, :]).sum(-1) / (aR * aR).sum(-1)[:, None] / LROW_J[R][:, None]; del rR, aR
        rest = (ds[ch['par']][:, :, None] * (anew + EPS)[:, None, :]).astype(np.float32)
    dc = ((cnew - .5) / S.C0).astype(np.float32)
    solve_info = None
    if SOLVE > 0 and not nB:
        ts_ = time.time()
        asm = Assembled(patches, R, ch, dc, rest)
        a_sol, sh_hist, nv_ = writeback_solve(asm, len(cp), anew, sh_R[ch['par']], None if rest is None else ds[ch['par']], TEXS, TS, SOLVE); del asm
        solve_info = dict(iters=len(sh_hist) - 1, views=nv_, rms255=sh_hist, mean_abs_change=round(float(np.abs(a_sol - anew).mean()), 4),
                          clipped_frac=round(float(((a_sol <= 0) | (a_sol >= 1)).mean()), 4), secs=round(time.time() - ts_, 1))
        log('write-back solve (pseudo-inverse of the pano-centre render on the null children):', json.dumps(solve_info))
        anew = a_sol; del a_sol
        cnew = np.clip(sh_R[ch['par']] * (anew + EPS) - EPS, 0, 1e3)
        if rest is not None: rest = (ds[ch['par']][:, :, None] * (anew + EPS)[:, None, :]).astype(np.float32)
        dc = ((cnew - .5) / S.C0).astype(np.float32)
    ds = None
    del anew, cnew
    if nB:
        asm = Assembled(patches, R, ch, dc, rest); nA = asm.N; nP = asm.n_patch; nK = nA - nP - len(cp)
        w_ = anchor_weights(asm)
        # 对主视角有权重的边界子点属于值域：先验取父行自己的颜色（主视角已经把它们定住了），残差只剩"细分不恰好等于父高斯"那一点；
        # 权重恰为 0 的边界子点属于零空间：取补全纹理。于是留在原色里的只有画框边上一个子点宽的一线，而不是一个父高斯宽的一圈。
        jb_ = np.nonzero(w_[nA - nB:] > 0)[0] + (len(cp) - nB)
        pcol = cl.col[torch.as_tensor(prow[jb_], dtype=torch.long, device=DEV)]
        asm.col[torch.as_tensor(jb_ + (nA - len(cp)), dtype=torch.long, device=DEV)] = pcol
        dc[jb_] = pcol[:, 0, :].cpu().numpy()
        if rest is not None: rest[jb_] = pcol[:, 1:, :].cpu().numpy()
        del pcol
        r0 = np.abs(ab0 - anchor_raw(asm)).max(-1)
        reg = ndimage.binary_dilation(r0 > 0, iterations=8)
        up_, qp_, _, okp = project(sc.c0, sc.k0, S.W0, S.H0, asm.means[nK:nK + nP].cpu().numpy().astype(np.float64))
        selp = np.nonzero(okp & reg[qp_, up_] & (w_[nK:nK + nP] > 0))[0] + nK          # 残差附近的主视角贴片子点：和边界子点一起解
        selb = np.nonzero(w_[nA - nB:] > 0)[0] + nA - nB                                 # 对主视角有权重的边界子点
        xs, hist = border_project(asm, np.concatenate([selp, selb]), ab0); del asm, w_, reg
        bd = dict(rows=int(len(Bd)), children=int(nB), unknown_band=int(len(selb)), unknown_patch=int(len(selp)),
                  residual_px_before=int((r0 > 0).sum()), res255=[round(h_ * 255, 3) for h_ in hist[::20] + hist[-1:]], iters=len(hist) - 1)
        if hist[-1] * 255 <= BORDER_TOL:
            dc[selb - (nA - len(cp))] = xs[len(selp):]
            patch_fix = (selp, xs[:len(selp)].astype(np.float32), nK)
        else:                                     # 没收敛到容差：这一圈退回原样，结果与 keep 相同
            R = R[:nR0]; ch = {k_: v_[:nC0] for k_, v_ in ch.items()}; dc = dc[:nC0]; rest = None if rest is None else rest[:nC0]
            cp = ch['means']; prow = R[ch['par']]; nB = 0; bd['reverted'] = True
        log('frame border: project x = x0 + A0^+(y - A0 x0):', json.dumps(bd))
    ab0 = None
    maxdc = float(np.abs(S.C0 * dc.astype(np.float64) + .5 - base0[prow]).max())
    n_kept = len(vis_r) - (len(R) - nR0)
    child_px = np.round(np.percentile(screen_sigma(cp, ch['quats'], ch['scales']), [10, 50, 90, 99]), 2).tolist()
    par_px = np.round(np.percentile(screen_sigma(X[R], cl.quats[torch.as_tensor(R, device=DEV)].cpu().numpy(), cl.scl[R]), [10, 50, 90, 99]), 2).tolist()
    log('write-back: %d rows (%d of them straddle the anchor frame; left untouched %d, %d patch rows) -> %d children (%s); child sigma seen from the pano centre, anchor pixels q10/q50/q90/q99 %s'
        % (len(R), len(R) - nR0, n_kept, len(PR), len(cp), ('kappa %.2f anchor px' % tgt) if ANG_ON else ('target %.4f m = %.1f texels' % (tgt, tgt / tex)), child_px)
        + ' (their parents: %s); split frame: %s' % (par_px, 'ray' if RAY_ON else 'tangent'))
    np.savez_compressed(out / f'{jid}_墙面子点.npz', rows=R.astype(np.int32), par=ch['par'].astype(np.int32),
                        dc=dc.astype(np.float32 if nB else np.float16), tgt=tgt, frame=1, nmax=NMAX, n_main=nR0, ang=int(ANG_ON), ray=int(RAY_ON),
                        **({} if patch_fix is None else dict(patch_idx=(patch_fix[0] - patch_fix[2]).astype(np.int32), patch_dc=patch_fix[1])))

    # ------------------------------------------------------------ evaluation
    w, h = S.FW // 2, S.FH // 2
    with torch.inference_mode():
        jc3 = Assembled(patches, R, ch, dc, rest); del rest
        if patch_fix is not None:
            pfi = torch.as_tensor(patch_fix[0], dtype=torch.long, device=DEV); jc3.col[pfi, 0, :] = torch.as_tensor(patch_fix[1], device=DEV)
        f3s = [S.u8(jc3.render(cc, sc.kf, S.FW, S.FH)[0]) for cc in vcams]
        a3 = jc3.render(sc.c0, sc.k0, S.W0, S.H0)[0].clamp(0, 1).cpu().numpy()
        nC = len(cp)
        colW = torch.zeros_like(jc3.col); colW[:, 0, :] = -.5 / S.C0
        col0 = colW.clone(); colW[-nC:, 0, :] = .5 / S.C0
        if patch_fix is not None: colW[pfi, 0, :] = .5 / S.C0
        WS = [(jc3.render(cc, sc.kf, S.FW, S.FH, colors=colW)[0] - jc3.render(cc, sc.kf, S.FW, S.FH, colors=col0)[0])
              .mean(-1).clamp(0, 1).cpu().numpy() for cc in vcams]
        f1s = [S.u8(jc.render(cc, sc.kf, S.FW, S.FH)[0]) for cc in vcams]
        del jc3, colW, col0
        jb = Assembled(patches); ab = jb.render(sc.c0, sc.k0, S.W0, S.H0)[0].clamp(0, 1).cpu().numpy()
        # 被替换的父高斯在"只有主视角"那份云里的权重：子点并不恰好等于父高斯，足迹 = 父 ∪ 子
        keepb = torch.ones(cl.N, dtype=torch.bool, device=DEV)
        for p_ in patches: keepb[torch.as_tensor(sc.E0[p_['rows']], device=DEV)] = False
        posR = (torch.cumsum(keepb, 0) - 1)[torch.as_tensor(R, device=DEV)]
        colP = torch.zeros_like(jb.col); colP[:, 0, :] = -.5 / S.C0; colP[posR, 0, :] = .5 / S.C0
        WP = [jb.render(cc, sc.kf, S.FW, S.FH, colors=colP)[0].mean(-1).clamp(0, 1).cpu().numpy() for cc in vcams]
        del jb, colP, keepb, posR
    base_fid = dict(max255=round(float(np.abs(ab - aft).max() * 255), 2), mean255=round(float(np.abs(ab - aft).mean() * 255), 4))
    anchor_fid = dict(max255=round(float(np.abs(a3 - aft).max() * 255), 2), mean255=round(float(np.abs(a3 - aft).mean() * 255), 4))
    dA = np.abs(a3 - ab).max(-1); iy_, ix_ = np.unravel_index(int(dA.argmax()), dA.shape)
    anchor_fid['pixels_over_1'] = int((dA > 1 / 255.).sum()); anchor_fid['argmax_xy'] = [int(ix_), int(iy_)]
    anchor_fid['vs_same_assembly_max255'] = round(float(np.abs(a3 - ab).max() * 255), 2)
    anchor_fid['vs_same_assembly_mean255'] = round(float(np.abs(a3 - ab).mean() * 255), 4)
    log('anchor fidelity (completed cloud vs anchor-only result, anchor camera): %s | assembly without completion vs service cloud: %s'
        % (anchor_fid, base_fid))
    pfs = []
    for pv in prevs:
        f = pv / f'{jid}_墙面子点.npz'
        if not f.exists(): pfs.append(None); continue
        z = np.load(f); Rp = z['rows'].astype(np.int64); tp = float(z['tgt'])
        if 'frame' in z.files:
            nmx = int(z['nmax']) if 'nmax' in z.files else 10; nm_ = int(z['n_main']) if 'n_main' in z.files else len(Rp)
            ang_ = bool(int(z['ang'])) if 'ang' in z.files else False; ray_ = bool(int(z['ray'])) if 'ray' in z.files else False
            chp = split_rows(Rp[:nm_], tp, nmx, ang_, ray_)
            if nm_ < len(Rp): chp = cat_children(chp, split_rows(Rp[nm_:], tp, nmx, ang_, ray_), nm_)
        else: chp = wall_children_old(Rp, child_counts_old(Rp, tp))
        if len(chp['par']) != len(z['par']): pfs.append(None); log('prev', pv, 'child count mismatch'); continue
        with torch.inference_mode():
            jp = Assembled(patches, Rp, chp, z['dc'].astype(np.float32))
            pfs.append([S.u8(jp.render(cc, sc.kf, S.FW, S.FH)[0]) for cc in vcams]); del jp
        del chp; torch.cuda.empty_cache()
    ncol = 3 + len(prevs)
    grid = Image.new('RGB', (ncol * w, len(views) * (h + 22)), (14, 15, 17)); dr = ImageDraw.Draw(grid)
    vrows = []
    for i, (a, cc, b, m) in enumerate(zip(views, vcams, vbefore, vwall)):
        f1, f3 = f1s[i], f3s[i]; fp = [x[i] if x is not None else None for x in pfs]
        Image.fromarray(f3).save(out / f'{jid}_补全_yaw{a:+d}.jpg', quality=90)
        Image.fromarray(b.astype(np.uint8)).save(out / f'{jid}_原始_yaw{a:+d}.jpg', quality=90)       # 前后对比用的全分辨率帧（只存服务器）
        Image.fromarray(f1).save(out / f'{jid}_只主视角_yaw{a:+d}.jpg', quality=90)
        d1 = np.abs(f1.astype(np.int16) - b).max(-1); d3 = np.abs(f3.astype(np.int16) - b).max(-1)
        dd = np.abs(f3.astype(np.int16) - f1).max(-1)
        ui_, qi_, z_, ok_ = project(cc, sc.kf, S.FW, S.FH, X[rows])
        own = np.zeros(b.shape[:2], bool); own[qi_[ok_], ui_[ok_]] = True
        own = ndimage.binary_closing(own, iterations=2) & m
        outside = ~ndimage.binary_dilation(m | own, iterations=8)
        comp = ndimage.binary_erosion(own & (d1 <= 8), iterations=3)
        anch = ndimage.binary_erosion(own & (d1 > 8), iterations=3)
        bound = 255. * WS[i] * maxdc + 1.5
        nochild = WS[i] < .5 / 255
        nofoot = nochild & (WP[i] < .5 / 255)
        em = S.M.emotions([b, f1] + [x for x in fp if x is not None] + [f3])
        idl, okI = ideal_view(cc, TEXS, TS, f3)
        idl_full = np.where((own & okI)[..., None], idl, f3).astype(np.uint8)
        Image.fromarray(idl_full).save(out / f'{jid}_理想_yaw{a:+d}.jpg', quality=90)
        em_idl = S.M.emotions([idl_full])[0][emo]            # 理想渲染（直接读图册）的情感分数：分数掉在算子上还是掉在内容上
        vr = dict(yaw=a, cover_anchor=round(float(((d1 > 8) & own).sum() / max(1, own.sum())), 4),
                  cover=round(float(((d3 > 8) & own).sum() / max(1, own.sum())), 4),
                  leak_frac_vs_sam=round(float((d3[outside] > 8).mean()), 5) if outside.any() else 0.,
                  change_off_footprint_max=int(dd[nofoot].max()) if nofoot.any() else 0,
                  change_off_children_max=int(dd[nochild].max()) if nochild.any() else 0,
                  footprint_frac=round(float(1 - nofoot.mean()), 4),
                  bound_violation_frac=round(float((dd > bound).mean()), 6),
                  hf_anchor_edit=hf(f3, anch), hf_prev=[hf(x, comp) for x in fp], hf_new=hf(f3, comp),
                  hf_orig=hf(b, comp), hf_ideal=hf(idl, comp & okI), hf_ideal_anchor=hf(idl, anch & okI),
                  psnr_ideal=(round(float(-10 * np.log10(max(float(((f3.astype(np.float32) - idl)[comp & okI] ** 2).mean()), 1e-9) / 255. ** 2)), 2) if (comp & okI).sum() >= 500 else None),
                  emo_orig_anchor_prevs_new=[round(e[emo], 4) for e in em], emo_ideal=round(float(em_idl), 4))
        vrows.append(vr)
        y = i * (h + 22)
        for j, im in enumerate([b, f1] + fp + [f3]):
            if im is not None: grid.paste(Image.fromarray(im).resize((w, h), Image.LANCZOS), (j * w, y + 22))
        dr.text((8, y + 5), 'yaw %+4d  orig | anchor-only | %s | %s   hf prev %s new %s (anchor %s)   off-footprint max %d   %s %s' % (
            a, ' | '.join(x.name for x in prevs), VER, vr['hf_prev'], vr['hf_new'], vr['hf_anchor_edit'],
            vr['change_off_footprint_max'], emo, '/'.join('%.2f' % e for e in vr['emo_orig_anchor_prevs_new'])),
            fill=(235, 230, 220))
    grid.save(out / f'{jid}_对比.jpg', quality=88)
    js = dict(text=st['text'], planner=st.get('planner'), change=st['found'][0]['change'], emotion=emo,
              range_frac=round(float(kdir.sum() / present.sum()), 4), lib_frac=round(float(libm.sum() / present.sum()), 4),
              map_plane=jmap, planes=[dict(az=round(p['az']), W=p['W'], lib=lib_cnt[k]) for k, p in enumerate(planes)],
              transport=used, correspondence=corr, two_samples=two, assembly_vs_service=base_fid,
              holdout=ho, cg=[nit, rres], rings=rings, anchor_fidelity=anchor_fid, maxdc=maxdc,
              content=dict(SS=TS, fine_texel=tex / TS, children_by='angle' if ANG_ON else 'metres', frame='ray' if RAY_ON else 'tangent', solve=solve_info, child_sigma_anchor_px=child_px, parent_sigma_anchor_px=par_px, res_weight=RES), resolution=res_acc,
              rows_split=int(len(R)), anchor_visible_rows_kept=int(n_kept), inst_gamut=gamut_info, border=bd, null_rule=NULLROWS, rows_reverted=n_rev, exact_rounds=ex_log, children=int(len(cp)), child_tgt=tgt,
              secs=round(time.time() - tj, 1), views=vrows)
    stats['jobs'][jid] = js
    log(json.dumps(js, ensure_ascii=False))
    del jc, ch, Pfull, PfullF, TEXS, Lk_t, lib_t; torch.cuda.empty_cache()

(out / '统计.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1))
log('done')
