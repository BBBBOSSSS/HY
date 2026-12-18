import torch
from worldrecon import pipeline
from worldrecon.hyworldmirror.models.layers.mlp import Mlp

original = Mlp.forward
chunk = 32768

def forward(self, x):
    if self.training or torch.is_grad_enabled() or x.numel() <= chunk * x.shape[-1]:
        return original(self, x)
    flat = x.reshape(-1, x.shape[-1])
    out = None
    for i in range(0, flat.shape[0], chunk):
        block = original(self, flat[i:i + chunk])
        if out is None:
            out = block.new_empty((flat.shape[0], block.shape[-1]))
        out[i:i + chunk].copy_(block)
        del block
    return out.reshape(*x.shape[:-1], out.shape[-1])

Mlp.forward = forward
print(f"WorldMirror standalone: pointwise MLP chunks of {chunk} tokens.", flush=True)
pipeline.main()
