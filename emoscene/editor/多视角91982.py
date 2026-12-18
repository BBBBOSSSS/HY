# -*- coding: utf-8 -*-
"""v9.19.82: how far does an anchor-view edit reach?  Stand at the anchor camera position, turn around (yaw), and render
each finished job: original | edited | the named surface coloured by whether it changed (SAM3 on each original view:
green = changed, red = still original).

usage: 多视角91982.py <scene> <jid,jid,...> <out_dir>"""
import sys, math, json
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
import 服务91982 as S

name, jids, out = sys.argv[1], sys.argv[2].split(','), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
YAWS = [0, 45, 90, 135, 180, -135, -90, -45]
DIFF = 8                                   # /255: a pixel counts as changed above this
sc = S.Scene(name)
up = -sc.c0[:3, 1]
cams = []
for a in YAWS:
    cc = np.eye(4); cc[:3, :3] = np.matmul(S.rot(up, math.radians(a)), sc.c0[:3, :3]); cc[:3, 3] = sc.c0[:3, 3]
    cams.append(cc)

from transformers import Sam3Model, Sam3Processor
sp = Sam3Processor.from_pretrained(S.MODELS / 'sam3', local_files_only=True)
sn = Sam3Model.from_pretrained(S.MODELS / 'sam3', local_files_only=True, torch_dtype=torch.bfloat16).to(S.AUX).eval()


@torch.inference_mode()
def seg(img, text):
    args = sp(images=Image.fromarray(img), text=text, return_tensors='pt').to(S.AUX)
    args['pixel_values'] = args['pixel_values'].to(torch.bfloat16)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        res = sp.post_process_instance_segmentation(sn(**args), threshold=.3, mask_threshold=.5,
                                                    target_sizes=[img.shape[:2]])[0]
    return res['masks'].any(0).cpu().numpy() if len(res['scores']) else np.zeros(img.shape[:2], bool)


with torch.inference_mode():
    before = [S.u8(sc.cloud.render(cc, sc.kf, S.FW, S.FH)[0]) for cc in cams]
stats = {}
for jid in jids:
    st = json.loads((S.JOBS / jid / '作业.json').read_text())
    target = st['found'][0]['target']
    with torch.inference_mode():
        jc = S.StateCloud(sc, S.load_state(sc, jid))
        after = [S.u8(jc.render(cc, sc.kf, S.FW, S.FH)[0]) for cc in cams]
    w, h = S.FW // 2, S.FH // 2
    grid = Image.new('RGB', (3 * w, len(YAWS) * (h + 22)), (14, 15, 17))
    dr = ImageDraw.Draw(grid)
    rows = []
    for i, (a, b, f) in enumerate(zip(YAWS, before, after)):
        m = seg(b, target)
        chg = np.abs(f.astype(np.int16) - b.astype(np.int16)).max(-1) > DIFF
        frac = float((m & chg).sum() / max(1, m.sum()))
        ov = b.astype(np.float32) * .35
        ov[m & chg] = (60, 200, 110); ov[m & ~chg] = (225, 70, 60)
        y = i * (h + 22)
        for j, im in enumerate((b, f, ov.astype(np.uint8))):
            grid.paste(Image.fromarray(im).resize((w, h), Image.LANCZOS), (j * w, y + 22))
        txt = 'yaw %+4d deg   %s pixels %5.1f%% of frame   edited %5.1f%%' % (a, target, 100 * m.mean(), 100 * frac)
        dr.text((8, y + 5), txt, fill=(235, 230, 220))
        rows.append(dict(yaw=a, surface_px=round(float(m.mean()), 4), edited=round(frac, 4)))
        Image.fromarray(f).save(out / f'{jid}_yaw{a:+d}.jpg', quality=90)
    grid.save(out / f'{jid}_多视角.jpg', quality=88)
    stats[jid] = dict(text=st['text'], planner=st.get('planner'), change=st['found'][0]['change'], views=rows)
    print(jid, json.dumps(stats[jid], ensure_ascii=False), flush=True)
(out / '统计.json').write_text(json.dumps(stats, ensure_ascii=False, indent=1))
