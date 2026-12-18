import os, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from plyfile import PlyData, PlyElement
MODELS = Path(os.environ["MODEL_ROOT"])
QWEN = Path(os.environ["QWEN_PANO_BASE"])

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def load_ply(path):return PlyData.read(path)['vertex'].data

def save_ply(path,data):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    PlyData([PlyElement.describe(data,'vertex')],text=False).write(tmp);tmp.replace(path)

def xyz_of(d):return np.stack([d['x'],d['y'],d['z']],1).astype(float)

def opacity_of(d):return 1/(1+np.exp(-d['opacity'].astype(float)))

def scales_of(d):return np.exp(np.stack([d[f'scale_{i}'] for i in range(3)],1).astype(float))

def quats_of(d):return np.stack([d[f'rot_{i}'] for i in range(4)],1).astype(float)

def quat2mat(q):return Rotation.from_quat(np.roll(np.asarray(q,float),-1,axis=-1)).as_matrix()
