import os
from pathlib import Path
import numpy as np
import torch

def fitted_data(folder,step):
    cloud=folder/f'ply/point_cloud_{step}.ply'
    cloud = Path(os.environ.get("EMOSCENE_PLY", cloud))
    if not cloud.is_file():
        raise FileNotFoundError(cloud)
    ck=torch.load(folder/f'ckpts/ckpt_{step}_rank0.pt',map_location='cpu',mmap=True,weights_only=False)
    return cloud,np.asarray(ck['transform'],dtype=np.float64)

def camera_for(raw,transform):
    c=transform@raw
    c[:3,:3]/=np.cbrt(np.linalg.det(transform[:3,:3]))
    return c
