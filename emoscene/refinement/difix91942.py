"""v9.19.28: Difix3D+ (CVPR 2025, nvidia/difix_ref, local weights) rebuilt as a function: one step at t=199, prompt "remove degradation",
two-view batch [render, reference] (the UNet's self-attention spans both views), VAE skip activations from encoder to decoder.
v9.19.50 E1 (GTCA): optional 3D Geometry-Transport Cross-View Attention bias injected into low-res UNet attn1 blocks
(down_blocks.2, mid_block, up_blocks.1) when target/ref depth & cameras are provided. No retraining; zero bias when geom=None."""
import sys, math
import numpy as np, torch, torch.nn.functional as Fn
import os
M = os.path.join(os.environ["MODEL_ROOT"], "Difix3D-ref")
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from difix_vae91942 import AutoencoderKL as DVAE
from difix_unet91942 import UNet2DConditionModel as DUNet
from diffusers import DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer

GTCA_SIGMA = 1.5     # token-grid Gaussian kernel std
GTCA_GAMMA = 2.0     # geometric alignment logit boost
GTCA_OCC = 1.5       # occlusion suppression on ref columns
GTCA_TAU_SPAN = 0.05 # depth occlusion tolerance = 0.05 * span


class GTCAAttnProcessor:
    """Self-attention processor over [target (N), ref (N)] with analytic 3D geometry-transport logit bias."""
    def __init__(self, state, gamma=GTCA_GAMMA):
        self.state = state
        self.gamma = gamma

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        bsz, seq_len, _ = hidden_states.shape
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        query = attn.to_q(hidden_states)
        enc = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        if attn.norm_cross and encoder_hidden_states is not None:
            enc = attn.norm_encoder_hidden_states(enc)
        key = attn.to_k(enc)
        value = attn.to_v(enc)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(bsz, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(bsz, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(bsz, -1, attn.heads, head_dim).transpose(1, 2)

        bias = self.state.get(seq_len)
        attn_mask = attention_mask
        if bias is not None and encoder_hidden_states is None:
            b_add = (self.gamma * bias).to(dtype=query.dtype, device=query.device)
            attn_mask = b_add if attn_mask is None else (attn_mask + b_add)

        hidden_states = Fn.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        hidden_states = hidden_states.transpose(1, 2).reshape(bsz, -1, attn.heads * head_dim).to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


def build_gtca_biases(geom, size=(1024, 576), dev='cuda'):
    """Build [1, 1, 2N, 2N] logit bias for token grids (H_tok, W_tok) in [(18,32), (9,16)] corresponding to 1024x576 UNet down2/mid/up1."""
    W_, H_ = size
    dt = np.asarray(geom['dep_t'], dtype=np.float64)
    dr = np.asarray(geom['dep_r'], dtype=np.float64)
    ct = np.asarray(geom['c_t'], dtype=np.float64)
    kt = np.asarray(geom['k_t'], dtype=np.float64)
    cr = np.asarray(geom['c_r'], dtype=np.float64)
    kr = np.asarray(geom['k_r'], dtype=np.float64)
    wt, ht = int(geom['w_t']), int(geom['h_t'])
    wr, hr = int(geom['w_r']), int(geom['h_r'])
    tau_z = GTCA_TAU_SPAN * float(geom.get('span', 1.0))

    # Scale intrinsics to internal UNet input (W_, H_)
    kt_s = kt.copy(); kt_s[0] *= W_ / wt; kt_s[1] *= H_ / ht
    kr_s = kr.copy(); kr_s[0] *= W_ / wr; kr_s[1] *= H_ / hr
    dt_t = torch.as_tensor(dt, dtype=torch.float32, device=dev)[None, None]
    dr_t = torch.as_tensor(dr, dtype=torch.float32, device=dev)[None, None]
    R_t = torch.as_tensor(ct[:3, :3], dtype=torch.float32, device=dev)
    t_t = torch.as_tensor(ct[:3, 3], dtype=torch.float32, device=dev)
    R_r = torch.as_tensor(cr[:3, :3], dtype=torch.float32, device=dev)
    t_r = torch.as_tensor(cr[:3, 3], dtype=torch.float32, device=dev)

    biases = {}
    for stride in (32, 64):   # down2/up1: 18x32 -> N=576, 2N=1152; mid: 9x16 -> N=144, 2N=288
        htok, wtok = H_ // stride, W_ // stride
        N = htok * wtok
        # Downsample depth maps to token grid
        dt_g = Fn.interpolate(dt_t, size=(htok, wtok), mode='bilinear', align_corners=False)[0, 0]
        dr_g = Fn.interpolate(dr_t, size=(htok, wtok), mode='bilinear', align_corners=False)[0, 0]
        ys, xs = torch.meshgrid(torch.arange(htok, device=dev, dtype=torch.float32),
                                torch.arange(wtok, device=dev, dtype=torch.float32), indexing='ij')
        # Pixel centers in (W_, H_)
        u_px = (xs + 0.5) * stride
        v_px = (ys + 0.5) * stride
        z_t = dt_g.reshape(-1)
        valid_t = torch.isfinite(z_t) & (z_t > 0.02)
        z_safe = torch.where(valid_t, z_t, torch.ones_like(z_t))
        # Unproject target tokens to world 3D
        x_c = (u_px.reshape(-1) - float(kt_s[0, 2])) / float(kt_s[0, 0]) * z_safe
        y_c = (v_px.reshape(-1) - float(kt_s[1, 2])) / float(kt_s[1, 1]) * z_safe
        P_c = torch.stack([x_c, y_c, z_safe], dim=-1)
        P_w = torch.matmul(P_c, R_t.transpose(0, 1)) + t_t[None, :]
        # Project to reference camera
        P_r = torch.matmul(P_w - t_r[None, :], R_r)
        z_r = P_r[:, 2]
        z_r_safe = z_r.clamp_min(1e-4)
        u_r = (P_r[:, 0] / z_r_safe * float(kr_s[0, 0]) + float(kr_s[0, 2])) / stride - 0.5
        v_r = (P_r[:, 1] / z_r_safe * float(kr_s[1, 1]) + float(kr_s[1, 2])) / stride - 0.5
        in_r = valid_t & (z_r > 0.02) & (u_r >= -0.5) & (u_r <= wtok - 0.5) & (v_r >= -0.5) & (v_r <= htok - 0.5)
        # Reference token coordinates [N]
        ref_u = xs.reshape(-1)
        ref_v = ys.reshape(-1)
        ref_d = dr_g.reshape(-1)
        # Sample reference depth at projected coordinate for occlusion test
        ui = u_r.round().long().clamp(0, wtok - 1)
        vi = v_r.round().long().clamp(0, htok - 1)
        dr_at = dr_g[vi, ui]
        vis = in_r & torch.isfinite(dr_at) & (dr_at > 0.02) & (z_r <= dr_at + tau_z)

        # Pairwise spatial Gaussian kernel between projected target token i and ref token j
        du = u_r[:, None] - ref_u[None, :]
        dv = v_r[:, None] - ref_v[None, :]
        kern = torch.exp(-(du * du + dv * dv) / (2.0 * GTCA_SIGMA * GTCA_SIGMA))
        # Per-ref-token depth consistency gate
        dep_ok = (z_r[:, None] <= ref_d[None, :] + tau_z) & torch.isfinite(ref_d[None, :]) & (ref_d[None, :] > 0.02)
        tr_block = torch.where(vis[:, None], kern * dep_ok.float(), torch.full_like(kern, -GTCA_OCC))

        # Assemble [1, 1, 2N, 2N]: only target-query -> ref-key quadrant gets bias; ref-query stays clean
        B = torch.zeros((2 * N, 2 * N), dtype=torch.float32, device=dev)
        B[:N, N:] = tr_block
        biases[2 * N] = B[None, None]
    return biases


class Difix:
    def __init__(self, dev='cuda', size=(1024, 576), gtca=True):
        self.dev = dev; self.size = size
        self.vae = DVAE.from_pretrained(M, subfolder='vae').to(dev).eval()
        self.unet = DUNet.from_pretrained(M, subfolder='unet').to(dev).eval()
        self._gtca_state = {}
        self.gtca_blocks = 0
        if gtca:
            for name, mod in self.unet.named_modules():
                if name.endswith('.attn1') and any(p in name for p in ('down_blocks.2.', 'mid_block.', 'up_blocks.1.')):
                    mod.set_processor(GTCAAttnProcessor(self._gtca_state))
                    self.gtca_blocks += 1
        tok = CLIPTokenizer.from_pretrained(M, subfolder='tokenizer')
        te = CLIPTextModel.from_pretrained(M, subfolder='text_encoder').to(dev).eval()
        ids = tok(['remove degradation'], max_length=tok.model_max_length, padding='max_length', truncation=True, return_tensors='pt').input_ids.to(dev)
        with torch.no_grad(): self.emb = te(ids)[0]
        del te; torch.cuda.empty_cache()
        self.sched = DDPMScheduler.from_pretrained(M, subfolder='scheduler')
        self.sched.set_timesteps(timesteps=[199], device=dev)
        self.sched.alphas_cumprod = self.sched.alphas_cumprod.to(dev)
        self.t = torch.tensor([199], device=dev)

    @torch.no_grad()
    def fix(self, img, ref, geom=None):
        h, w = img.shape[:2]; W_, H_ = self.size
        self._gtca_state.clear()
        if geom is not None and self.gtca_blocks > 0:
            self._gtca_state.update(build_gtca_biases(geom, size=self.size, dev=self.dev))
        x = torch.stack([torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32) for a in (img, ref)]).permute(0, 3, 1, 2).to(self.dev)
        x = Fn.interpolate(x, size=(H_, W_), mode='bicubic', align_corners=False).clamp(0, 1) * 2 - 1
        z = self.vae.encode(x).latent_dist.sample() * self.vae.config.scaling_factor
        pred = self.unet(z, self.t, encoder_hidden_states=self.emb.repeat(2, 1, 1)).sample
        zd = self.sched.step(pred, self.t, z, return_dict=True).prev_sample
        self.vae.decoder.incoming_skip_acts = self.vae.encoder.current_down_blocks
        out = self.vae.decode(zd / self.vae.config.scaling_factor).sample.clamp(-1, 1)
        self._gtca_state.clear()
        o = Fn.interpolate(out[:1], size=(h, w), mode='bicubic', align_corners=False)[0].permute(1, 2, 0).float().cpu().numpy()
        return np.clip((o + 1) / 2, 0, 1)


if __name__ == '__main__':
    from PIL import Image
    a = np.asarray(Image.open(sys.argv[1]).convert('RGB'), 'f4') / 255.
    r = np.asarray(Image.open(sys.argv[2]).convert('RGB').resize((a.shape[1], a.shape[0])), 'f4') / 255.
    d = Difix(); import time; t0 = time.time(); o = d.fix(a, r)
    print('difix %.2fs gtca_blocks=%d' % (time.time() - t0, d.gtca_blocks), flush=True)
    Image.fromarray((o * 255).round().astype('u1')).save(sys.argv[3])
