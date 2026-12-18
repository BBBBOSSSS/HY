#!/usr/bin/env bash
# Run against the HY environment. Only synthetic inputs and CPU code.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export CUDA_VISIBLE_DEVICES='' V91982_NO_GPU=1 PYTHONDONTWRITEBYTECODE=1
export EMOSCENE_WORK="$work" EMOSCENE_JOBS="$work/jobs" EMOSCENE_EMOTION=sadness
source "$here/world/common.sh"
cd "$work"
export PYTHONPATH="$EMO:$EMO/editor:$EMO/scorer:$EMO/refinement:$PYTHONPATH"
python "$EMO/panorama.py" --help >/dev/null
python - <<'PY'
from pathlib import Path
from PIL import Image
from prepare import prepare, normalize
src = Path("example.jpg")
Image.new("RGB",(960,640)).save(src)
prepare(src,"room","sadness","indoor")
try:
    prepare(src,"room","fear","indoor")
except ValueError:
    pass
else:
    raise AssertionError("different jobs must not share cached results")
Image.new("RGB",(1952,960)).save("raw.png")
normalize(Path("raw.png"),Path("erp.png"))
assert Image.open("erp.png").size == (1920,960)
assert Image.open("raw.png").size == (1952,960)
PY
bash "$S/run_00_prepare_scene.sh" --name room --scene-type indoor --panorama "$work/erp.png"
python - <<'PY'
import numpy as np
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
from common91942 import load_ply, save_ply, xyz_of
from qwen91942 import register
import 服务91982 as service
import score
import difix91942
from compare import camera_for
import torch
assert not torch.cuda.is_available()
from research.credit55 import attribute, trust, branch
from research.attention54 import DepthFuse
from research.pool16 import pool
from types import SimpleNamespace
import os, sys
sys.path.insert(0, str(Path(os.environ["HY2_CODE_ROOT"])/"hyworld2/panogen"))
from pipeline_with_qwen_image import GENERAL_NEGATIVE_PROMPT, GENERAL_POSITIVE_PREFIX, GENERAL_POSITIVE_SUFFIX, circular_blend_edges
from qwen_image import PanoDiffusionPipeline
x=torch.rand(8,3,4)
assert torch.allclose(attribute(x).sum(0),x[0]-x[7],atol=1e-6)
ev=torch.ones(2,6,8)
xyz=torch.rand(6,3)
weights=trust(xyz,ev)
g=SimpleNamespace(m=xyz,q=torch.zeros(6,4),s=torch.zeros(6,3),op=torch.ones(6)*.5,sh=torch.zeros(6,4,3))
p,parents,r=branch(g,weights,ev,[[xyz],[-xyz]],budget=2)
assert len(parents)==8 and torch.isfinite(r).all()
depth,_,attention=DepthFuse()(torch.zeros(2,10),torch.zeros(2,4,15))
assert torch.all(attention[:,-1]==1)
rows=[{"view":v,"项":[{"动作":"add","方面":"color","文本":"blue"}]} for v in [0,0,1]]
assert pool(rows,[])[0][0]["票"]==2
assert Image.open("runs/room/scene/panorama.png").size == (1920,960)
with TestClient(service.app) as client:
    assert client.get("/").status_code == 200
    assert client.get("/api/status").json()["no_gpu"]
    assert client.post("/api/edit",json={"text":""}).status_code == 400
    result = client.post("/api/edit",json={"text":"让墙壁更温馨","planner":"run8"})
    assert result.status_code == 200, result.text
    jid=next(iter(service.JOBS_STATE))
    assert client.get("/api/job/"+jid).json()["planner"] == "run8"
    assert client.get("/api/job/"+jid+"/ply").status_code == 404
data=np.zeros(2,dtype=[(k,"f4") for k in "xyz"])
data["x"]=[1,2]
save_ply("test.ply",data)
assert xyz_of(load_ply("test.ply"))[:,0].tolist()==[1,2]
assert np.allclose(camera_for(np.eye(4),np.diag([2.,2.,2.,1.])), np.eye(4))
rgb=np.zeros((80,80,3),np.uint8)
reg,out=register(rgb,rgb,np.zeros((80,80)))
assert np.array_equal(rgb,out)
print("CPU smoke passed: input, ERP, HY stage 00, editor API, registration, PLY, cameras, scorer and Difix imports")
PY
