# 用途：Stage 01 的官方 HY-Pano Qwen 全景扩散实现；保持与腾讯上游算法一致。
# Copyright 2025 Qwen-Image Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import (
    QwenImageEditPlusPipeline,
    PipelineImageInput,
    QwenImagePipelineOutput,
    calculate_shift,
    retrieve_timesteps,
    calculate_dimensions,
)
from diffusers.utils import is_torch_xla_available, logging

try:
    from diffusers.models.autoencoders.vae import DecoderOutput
except ImportError:
    from diffusers.models.vae import DecoderOutput

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm
    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False

logger = logging.get_logger(__name__)

# Target pixel counts for the two preprocessing passes.
# Condition images fed to the text encoder use a small thumbnail (~384×384),
# while images fed to the VAE use a higher-resolution crop (~1024×1024).
CONDITION_IMAGE_SIZE = 384 * 384
VAE_IMAGE_SIZE = 1024 * 1024

AFFECT_FACTOR_ORDER = (
    "semantic",
    "layout",
    "texture",
    "lighting",
    "object",
    "material_color",
    "atmosphere",
)
AFFECT_FACTOR_TOKEN_OFFSETS = {
    "semantic": 0,
    "layout": 4,
    "texture": 8,
    "lighting": 10,
    "object": 12,
    "material_color": 16,
    "atmosphere": 19,
}
DEFAULT_AFFECT_FACTOR_SCHEDULES = {
    "semantic": (0.20, 1.00),
    "layout": (0.08, 0.62),
    "lighting": (0.22, 0.85),
    "texture": (0.55, 1.00),
    "object": (0.08, 0.62),
    "material_color": (0.38, 0.92),
    "atmosphere": (0.12, 1.00),
}


def fuse_affect_conditioning(
    prompt_embeds: torch.Tensor,
    prompt_embeds_mask: Optional[torch.Tensor],
    affect_tokens: Optional[torch.Tensor],
    affect_scale: float = 1.0,
    orthogonalize_affect: bool = True,
    affect_mode: str = "orthogonal_add",
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Prepend CogAff tokens to the conditional text stream.

    A zero scale is a strict no-op: no zero tokens are inserted, so a same-seed
    baseline remains bitwise on the original HY-Pano conditioning path.
    """
    if affect_tokens is None or float(affect_scale) == 0.0:
        return prompt_embeds, prompt_embeds_mask
    if affect_tokens.ndim != 3:
        raise ValueError(f"affect_tokens must be [B,N,D], got {tuple(affect_tokens.shape)}")
    if affect_tokens.shape[0] == 1 and prompt_embeds.shape[0] > 1:
        affect_tokens = affect_tokens.expand(prompt_embeds.shape[0], -1, -1)
    if affect_tokens.shape[0] != prompt_embeds.shape[0]:
        raise ValueError(
            f"affect token batch mismatch: {affect_tokens.shape[0]} != {prompt_embeds.shape[0]}"
        )
    if affect_tokens.shape[-1] != prompt_embeds.shape[-1]:
        raise ValueError(
            f"affect token width mismatch: {affect_tokens.shape[-1]} != {prompt_embeds.shape[-1]}"
        )
    tokens = affect_tokens.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype)
    if orthogonalize_affect:
        content = prompt_embeds.float()
        if prompt_embeds_mask is None:
            pooled = content.mean(dim=1)
        else:
            weights = prompt_embeds_mask.to(content.dtype).unsqueeze(-1)
            pooled = (content * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        direction = torch.nn.functional.normalize(pooled, dim=-1, eps=1e-6)
        tokens_f = tokens.float()
        original_norm = tokens_f.norm(dim=-1, keepdim=True)
        parallel = (tokens_f * direction.unsqueeze(1)).sum(dim=-1, keepdim=True)
        tokens_f = tokens_f - parallel * direction.unsqueeze(1)
        projected_norm = tokens_f.norm(dim=-1, keepdim=True)
        rescale = torch.where(
            projected_norm > 1e-6,
            original_norm / projected_norm.clamp_min(1e-6),
            torch.ones_like(projected_norm),
        )
        tokens_f = tokens_f * rescale
        tokens = tokens_f.to(dtype=prompt_embeds.dtype)
    tokens = tokens * float(affect_scale)
    if not torch.isfinite(tokens).all():
        raise ValueError("affect_tokens contain NaN/Inf")
    if affect_mode == "orthogonal_add":
        fused = prompt_embeds.clone()
        n = min(tokens.shape[1], fused.shape[1])
        fused[:, :n] = fused[:, :n] + tokens[:, :n]
        return fused, prompt_embeds_mask
    if affect_mode != "concat_text":
        raise ValueError(f"Unsupported affect_mode: {affect_mode}")
    fused = torch.cat([tokens, prompt_embeds], dim=1)
    if prompt_embeds_mask is None:
        return fused, None
    affect_mask = torch.ones(
        tokens.shape[:2], device=prompt_embeds_mask.device, dtype=prompt_embeds_mask.dtype
    )
    return fused, torch.cat([affect_mask, prompt_embeds_mask], dim=1)


def affect_factor_schedule_weight(
    factor: str,
    progress: float,
    schedules: Optional[Dict[str, tuple[float, float]]] = None,
) -> float:
    """Smooth factor gate over denoising progress (0=high noise, 1=clean)."""
    schedule_map = schedules or DEFAULT_AFFECT_FACTOR_SCHEDULES
    if factor not in schedule_map:
        raise KeyError(f"missing diffusion schedule for affect factor: {factor}")
    start, end = (float(value) for value in schedule_map[factor])
    if not (0.0 <= start < end <= 1.0):
        raise ValueError(f"invalid {factor} schedule: {(start, end)}")
    progress = float(progress)
    if progress < start or progress > end or (progress == end and end < 1.0):
        return 0.0
    width = end - start
    ramp = min(0.15, width * 0.5)
    if progress < start + ramp:
        return max(0.0, min(1.0, (progress - start) / max(ramp, 1.0e-6)))
    if end < 1.0 and progress > end - ramp:
        return max(0.0, min(1.0, (end - progress) / max(ramp, 1.0e-6)))
    return 1.0


def build_affect_factor_prompt_deltas(
    baseline_prompt_embeds: torch.Tensor,
    baseline_prompt_mask: Optional[torch.Tensor],
    factor_tokens: Dict[str, torch.Tensor],
    *,
    orthogonalize_affect: bool,
    affect_mode: str,
    factor_offsets: Optional[Dict[str, int]] = None,
) -> Dict[str, torch.Tensor]:
    """Place independent factor tokens in non-overlapping prompt slots."""
    if affect_mode != "orthogonal_add":
        raise ValueError("factorized affect injection requires affect_mode='orthogonal_add'")
    unknown = sorted(set(factor_tokens) - set(AFFECT_FACTOR_ORDER))
    if unknown:
        raise ValueError(f"unknown affect factors: {unknown}")
    deltas: Dict[str, torch.Tensor] = {}
    offsets = factor_offsets or AFFECT_FACTOR_TOKEN_OFFSETS
    for factor in AFFECT_FACTOR_ORDER:
        tokens = factor_tokens.get(factor)
        if tokens is None:
            continue
        if tokens.ndim != 3:
            raise ValueError(f"{factor} tokens must be [B,N,D], got {tuple(tokens.shape)}")
        if factor not in offsets:
            raise KeyError(f"missing token offset for affect factor: {factor}")
        offset = int(offsets[factor])
        end = offset + tokens.shape[1]
        if end > baseline_prompt_embeds.shape[1]:
            raise ValueError(
                f"{factor} token slots [{offset}:{end}] exceed prompt length "
                f"{baseline_prompt_embeds.shape[1]}"
            )
        padded = tokens.new_zeros(tokens.shape[0], end, tokens.shape[-1])
        padded[:, offset:end] = tokens
        fused, _ = fuse_affect_conditioning(
            baseline_prompt_embeds,
            baseline_prompt_mask,
            padded,
            affect_scale=1.0,
            orthogonalize_affect=orthogonalize_affect,
            affect_mode="orthogonal_add",
        )
        deltas[factor] = fused - baseline_prompt_embeds
    return deltas


def compose_staged_affect_prompt(
    baseline_prompt_embeds: torch.Tensor,
    factor_deltas: Dict[str, torch.Tensor],
    *,
    progress: float,
    affect_scale: float,
    schedules: Optional[Dict[str, tuple[float, float]]] = None,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Compose one full-generation prompt condition for the current step."""
    if not factor_deltas or float(affect_scale) == 0.0:
        return baseline_prompt_embeds, {name: 0.0 for name in factor_deltas}
    weights = {
        name: affect_factor_schedule_weight(name, progress, schedules)
        for name in factor_deltas
    }
    active = [weight * factor_deltas[name] for name, weight in weights.items() if weight > 0]
    if not active:
        return baseline_prompt_embeds, weights
    delta = torch.stack(active, dim=0).sum(dim=0)
    return baseline_prompt_embeds + float(affect_scale) * delta, weights


def compose_staged_affect_append(
    baseline_prompt_embeds: torch.Tensor,
    baseline_prompt_mask: Optional[torch.Tensor],
    factor_tokens: Dict[str, torch.Tensor],
    *,
    progress: float,
    affect_scale: float,
    schedules: Optional[Dict[str, tuple[float, float]]] = None,
    factor_offsets: Optional[Dict[str, int]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, float]]:
    """把因素 token 追加为独立条件槽，避免覆盖参考图与基础文本。"""
    unknown = sorted(set(factor_tokens) - set(AFFECT_FACTOR_ORDER))
    if unknown:
        raise ValueError(f"unknown affect factors: {unknown}")
    offsets = factor_offsets or AFFECT_FACTOR_TOKEN_OFFSETS
    missing = sorted(set(factor_tokens) - set(offsets))
    if missing:
        raise KeyError(f"missing token offsets for affect factors: {missing}")
    ordered = sorted(factor_tokens, key=lambda name: int(offsets[name]))
    weights = {
        name: affect_factor_schedule_weight(name, progress, schedules)
        for name in ordered
    }
    appended: List[torch.Tensor] = []
    for name in ordered:
        tokens = factor_tokens[name]
        if tokens.ndim != 3:
            raise ValueError(
                f"{name} tokens must be [B,N,D], got {tuple(tokens.shape)}"
            )
        if tokens.shape[0] == 1 and baseline_prompt_embeds.shape[0] > 1:
            tokens = tokens.expand(baseline_prompt_embeds.shape[0], -1, -1)
        if tokens.shape[0] != baseline_prompt_embeds.shape[0]:
            raise ValueError(f"{name} token batch does not match prompt batch")
        if tokens.shape[-1] != baseline_prompt_embeds.shape[-1]:
            raise ValueError(f"{name} token width does not match prompt width")
        value = tokens.to(
            device=baseline_prompt_embeds.device,
            dtype=baseline_prompt_embeds.dtype,
        )
        appended.append(value * float(affect_scale) * float(weights[name]))
    if not appended:
        return baseline_prompt_embeds, baseline_prompt_mask, weights
    suffix = torch.cat(appended, dim=1)
    if not torch.isfinite(suffix).all():
        raise ValueError("affect factor tokens contain NaN/Inf")
    embeds = torch.cat([baseline_prompt_embeds, suffix], dim=1)
    if baseline_prompt_mask is None:
        return embeds, None, weights
    suffix_mask = torch.ones(
        suffix.shape[:2],
        device=baseline_prompt_mask.device,
        dtype=baseline_prompt_mask.dtype,
    )
    return embeds, torch.cat([baseline_prompt_mask, suffix_mask], dim=1), weights


def constrain_affect_noise_residual(
    baseline_prediction: torch.Tensor,
    affect_prediction: torch.Tensor,
    grid_height: int,
    grid_width: int,
    *,
    high_frequency_scale: float = 0.15,
    max_residual_ratio: float = 0.05,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Keep the per-step affect residual orthogonal, low-frequency and bounded.

    The constraint is applied after true CFG, so CFG cannot re-amplify a small
    conditional affect perturbation into a layout-changing denoising update.
    """
    if baseline_prediction.shape != affect_prediction.shape:
        raise ValueError("baseline/affect prediction shape mismatch")
    if baseline_prediction.shape[1] != grid_height * grid_width:
        raise ValueError("packed prediction length does not match ERP latent grid")
    base = baseline_prediction.float()
    residual = affect_prediction.float() - base
    # Remove the component parallel to the frozen baseline denoising direction.
    parallel = (residual * base).sum(dim=-1, keepdim=True) / base.square().sum(
        dim=-1, keepdim=True
    ).clamp_min(eps)
    residual = residual - parallel * base
    grid = residual.reshape(
        residual.shape[0], grid_height, grid_width, residual.shape[-1]
    ).permute(0, 3, 1, 2)
    low = F.avg_pool2d(grid, kernel_size=5, stride=1, padding=2)
    # Affect may alter broad tone/illumination; attenuate edge-scale changes that
    # tend to move furniture, doors and architectural boundaries.
    grid = low + float(high_frequency_scale) * (grid - low)
    residual = grid.permute(0, 2, 3, 1).reshape_as(residual)
    base_norm = base.norm(dim=-1, keepdim=True)
    residual_norm = residual.norm(dim=-1, keepdim=True)
    clip = (float(max_residual_ratio) * base_norm / residual_norm.clamp_min(eps)).clamp(max=1.0)
    return (base + residual * clip).to(dtype=affect_prediction.dtype)


class PanoDiffusionPipeline(QwenImageEditPlusPipeline):
    """Panorama-aware diffusion pipeline built on top of QwenImageEditPlusPipeline."""

    # ------------------------------------------------------------------
    # Main call
    # ------------------------------------------------------------------

    @torch.no_grad()
    def __call__(
        self,
        image: Optional[PipelineImageInput] = None,
        prompt: Union[str, List[str]] = None,
        negative_prompt: Union[str, List[str]] = None,
        true_cfg_scale: float = 4.0,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        sigmas: Optional[List[float]] = None,
        guidance_scale: Optional[float] = None,
        num_images_per_prompt: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds_mask: Optional[torch.Tensor] = None,
        affect_tokens: Optional[torch.Tensor] = None,
        affect_factor_tokens: Optional[Dict[str, torch.Tensor]] = None,
        affect_factor_schedules: Optional[Dict[str, tuple[float, float]]] = None,
        affect_factor_offsets: Optional[Dict[str, int]] = None,
        affect_scale: float = 1.0,
        orthogonalize_affect: bool = True,
        affect_mode: str = "orthogonal_add",
        affect_residual_guidance: bool = True,
        affect_high_frequency_scale: float = 0.15,
        affect_max_residual_ratio: float = 0.05,
        affect_start_fraction: float = 0.70,
        affect_layout_adapter: Optional[Any] = None,
        affect_layout_scale: float = 1.0,
        affect_layout_start_fraction: float = 0.20,
        affect_layout_end_fraction: float = 0.65,
        affect_layout_max_residual_ratio: float = 0.15,
        affect_factor_max_residual_ratio: float = 0.12,
        pano_safe_adapter: Optional[Any] = None,
        pano_safe_scale: float = 1.0,
        pano_safe_residual_guidance: bool = True,
        pano_safe_max_residual_ratio: float = 0.15,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
    ):
        # ── Output size ────────────────────────────────────────────────
        # Derive height/width from the input image's aspect ratio if not
        # specified, targeting a fixed pixel budget (1024²).
        image_size = image.size
        calculated_width, calculated_height = calculate_dimensions(
            1024 * 1024, image_size[0] / image_size[1]
        )
        height = height or calculated_height
        width = width or calculated_width

        # Snap to the nearest multiple of (vae_scale_factor × 2) so that the
        # VAE spatial downsampling and the transformer's 2× patch embedding both
        # divide evenly into the output resolution.
        multiple_of = self.vae_scale_factor * 2
        width = width // multiple_of * multiple_of
        height = height // multiple_of * multiple_of

        # 1. Check inputs
        self.check_inputs(
            prompt, height, width,
            negative_prompt=negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            max_sequence_length=max_sequence_length,
        )

        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device
        pano_safe_active = pano_safe_adapter is not None and float(pano_safe_scale) != 0.0
        if pano_safe_active:
            if float(pano_safe_scale) < 0.0:
                raise ValueError("Pano-safe 控制强度必须非负")
            if affect_tokens is not None or affect_factor_tokens or affect_layout_adapter is not None:
                raise ValueError("Pano-safe 控制不能与旧文本或旧空间情感注入混用")
            required_adapter_methods = ("bind_source_vae_grid", "build_control_samples")
            if any(not callable(getattr(pano_safe_adapter, name, None)) for name in required_adapter_methods):
                raise ValueError("Pano-safe 适配器缺少源 VAE 绑定或动态控制接口")
            if image is None or (isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels):
                raise ValueError("Pano-safe 控制需要可编码的源图，不能只传预编码 latent")
            if not (0.0 < float(pano_safe_max_residual_ratio) <= 1.0):
                raise ValueError("Pano-safe 残差比例必须位于 (0, 1]")

        # 3. Preprocess image
        # The input image is resized to two different resolutions:
        #   • condition_image  (~384²)  — low-res thumbnail fed to the
        #     multimodal text encoder (cross-attention keys/values).
        #   • vae_image        (~1024²) — high-res crop encoded by the VAE
        #     into the latent space and concatenated with the noisy latent.
        if image is not None and not (
            isinstance(image, torch.Tensor) and image.size(1) == self.latent_channels
        ):
            image_width, image_height = image.size
            condition_width, condition_height = calculate_dimensions(
                CONDITION_IMAGE_SIZE, image_width / image_height
            )
            vae_width, vae_height = calculate_dimensions(VAE_IMAGE_SIZE, image_width / image_height)
            condition_image = self.image_processor.resize(image, condition_height, condition_width)
            # unsqueeze(2) adds a temporal dimension expected by the 3-D VAE.
            vae_image = self.image_processor.preprocess(image, vae_height, vae_width).unsqueeze(2)

        # ── True CFG eligibility check ─────────────────────────────────
        has_neg_prompt = negative_prompt is not None or (
            negative_prompt_embeds is not None and negative_prompt_embeds_mask is not None
        )

        if true_cfg_scale > 1 and not has_neg_prompt:
            logger.warning(
                f"true_cfg_scale is passed as {true_cfg_scale}, but classifier-free guidance is "
                f"not enabled since no negative_prompt is provided."
            )
        elif true_cfg_scale <= 1 and has_neg_prompt:
            logger.warning(
                "negative_prompt is passed but classifier-free guidance is not enabled since "
                "true_cfg_scale <= 1"
            )

        # True CFG is active only when a negative prompt is given AND the scale
        # is above 1.  Otherwise a single forward pass per step is performed.
        do_true_cfg = true_cfg_scale > 1 and has_neg_prompt

        # Encode the conditional prompt (text + condition thumbnail).
        prompt_embeds, prompt_embeds_mask = self.encode_prompt(
            image=[condition_image], prompt=prompt,
            prompt_embeds=prompt_embeds, prompt_embeds_mask=prompt_embeds_mask,
            device=device, num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
        )
        baseline_prompt_embeds = prompt_embeds
        baseline_prompt_embeds_mask = prompt_embeds_mask
        legacy_affect_active = affect_tokens is not None and float(affect_scale) != 0.0
        prompt_embeds, prompt_embeds_mask = fuse_affect_conditioning(
            prompt_embeds,
            prompt_embeds_mask,
            affect_tokens,
            affect_scale,
            orthogonalize_affect,
            affect_mode,
        )
        factor_prompt_deltas: Dict[str, torch.Tensor] = {}
        factor_append_tokens: Dict[str, torch.Tensor] = {}
        if affect_factor_tokens and float(affect_scale) != 0.0:
            if affect_mode == "append_text":
                factor_append_tokens = dict(affect_factor_tokens)
            else:
                factor_prompt_deltas = build_affect_factor_prompt_deltas(
                    baseline_prompt_embeds,
                    baseline_prompt_embeds_mask,
                    affect_factor_tokens,
                    orthogonalize_affect=orthogonalize_affect,
                    affect_mode=affect_mode,
                    factor_offsets=affect_factor_offsets,
                )
        factor_affect_active = bool(factor_prompt_deltas or factor_append_tokens)
        affect_active = legacy_affect_active or factor_affect_active
        spatial_factor_tokens = {
            name: affect_factor_tokens[name]
            for name in ("layout", "object")
            if affect_factor_tokens and name in affect_factor_tokens
        }
        if do_true_cfg:
            # Encode the unconditional (negative) prompt separately.
            negative_prompt_embeds, negative_prompt_embeds_mask = self.encode_prompt(
                image=[condition_image], prompt=negative_prompt,
                prompt_embeds=negative_prompt_embeds,
                prompt_embeds_mask=negative_prompt_embeds_mask,
                device=device, num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
            )

        # 4. Prepare latent variables
        num_channels_latents = self.transformer.config.in_channels // 4
        latents, image_latents = self.prepare_latents(
            [vae_image],
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height, width,
            prompt_embeds.dtype,
            device, generator, latents,
        )
        if pano_safe_active:
            if image_latents is None:
                raise ValueError("Pano-safe 控制缺少源图 VAE 条件网格")
            pano_safe_adapter.bind_source_vae_grid(
                image_latents,
                grid_hw=(
                    vae_height // self.vae_scale_factor // 2,
                    vae_width // self.vae_scale_factor // 2,
                ),
            )

        # img_shapes tells the transformer the spatial extent of each sequence
        # segment so it can apply the correct positional embeddings.
        # Layout per sample: [output_shape, cond_shape]
        # where each shape is (1, H // vae_scale_factor // 2,
        #                         W // vae_scale_factor // 2).
        # The division by 2 accounts for the transformer's 2× patch embedding.
        img_shapes = [
            [
                (1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2),
                (1, vae_height // self.vae_scale_factor // 2, vae_width // self.vae_scale_factor // 2),
            ]
        ] * batch_size

        # 5. Prepare timesteps
        sigmas = (
            np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
            if sigmas is None else sigmas
        )
        image_seq_len = latents.shape[1]
        # calculate_shift adapts the flow-matching time shift μ based on the
        # sequence length so that longer sequences denoise more slowly.
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # Handle guidance
        if self.transformer.config.guidance_embeds and guidance_scale is None:
            raise ValueError("guidance_scale is required for guidance-distilled model.")
        elif self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        elif not self.transformer.config.guidance_embeds and guidance_scale is not None:
            logger.warning(
                f"guidance_scale is passed as {guidance_scale}, but ignored since the model "
                f"is not guidance-distilled."
            )
            guidance = None
        else:
            guidance = None

        if self.attention_kwargs is None:
            self._attention_kwargs = {}

        # Pre-compute per-sample text sequence lengths to avoid recomputing
        # them inside the loop; used by the transformer's attention mask logic.
        txt_seq_lens = (
            prompt_embeds_mask.sum(dim=1).tolist() if prompt_embeds_mask is not None else None
        )
        baseline_txt_seq_lens = (
            baseline_prompt_embeds_mask.sum(dim=1).tolist()
            if baseline_prompt_embeds_mask is not None else None
        )
        negative_txt_seq_lens = (
            negative_prompt_embeds_mask.sum(dim=1).tolist()
            if negative_prompt_embeds_mask is not None else None
        )

        # 6. Denoising loop
        self.scheduler.set_begin_index(0)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t

                # Concatenate the noisy output latent with the VAE-encoded
                # condition latents along the sequence dimension.
                latent_model_input = latents
                if image_latents is not None:
                    latent_model_input = torch.cat([latents, image_latents], dim=1)

                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                affect_step = legacy_affect_active and i >= int(
                    np.ceil(len(timesteps) * float(affect_start_fraction))
                )
                step_fraction = float(i) / max(len(timesteps) - 1, 1)
                if factor_append_tokens:
                    (
                        factor_prompt_embeds,
                        factor_prompt_mask,
                        factor_weights,
                    ) = compose_staged_affect_append(
                        baseline_prompt_embeds,
                        baseline_prompt_embeds_mask,
                        factor_append_tokens,
                        progress=step_fraction,
                        affect_scale=affect_scale,
                        schedules=affect_factor_schedules,
                        factor_offsets=affect_factor_offsets,
                    )
                else:
                    factor_prompt_embeds, factor_weights = compose_staged_affect_prompt(
                        baseline_prompt_embeds,
                        factor_prompt_deltas,
                        progress=step_fraction,
                        affect_scale=affect_scale,
                        schedules=affect_factor_schedules,
                    )
                    factor_prompt_mask = baseline_prompt_embeds_mask
                factor_step = any(weight > 0 for weight in factor_weights.values())
                spatial_factor_step = any(
                    factor_weights.get(name, 0.0) > 0
                    for name in spatial_factor_tokens
                )
                spatial_affect_tokens = (
                    spatial_factor_tokens if spatial_factor_tokens else affect_tokens
                )
                layout_step = (
                    spatial_affect_tokens is not None
                    and (affect_step or spatial_factor_step)
                    and affect_layout_adapter is not None
                    and float(affect_layout_scale) != 0.0
                    and float(affect_layout_start_fraction) <= step_fraction
                    < float(affect_layout_end_fraction)
                )
                if factor_step:
                    step_prompt_embeds = factor_prompt_embeds
                    if affect_step:
                        if prompt_embeds.shape != baseline_prompt_embeds.shape:
                            raise ValueError("legacy concat_text cannot be combined with factor injection")
                        if factor_append_tokens:
                            raise ValueError("legacy affect tokens cannot be combined with append_text")
                        step_prompt_embeds = step_prompt_embeds + (
                            prompt_embeds - baseline_prompt_embeds
                        )
                    step_prompt_mask = factor_prompt_mask
                    step_txt_seq_lens = (
                        factor_prompt_mask.sum(dim=1).tolist()
                        if factor_prompt_mask is not None
                        else None
                    )
                else:
                    step_prompt_embeds = prompt_embeds if affect_step else baseline_prompt_embeds
                    step_prompt_mask = (
                        prompt_embeds_mask if affect_step else baseline_prompt_embeds_mask
                    )
                    step_txt_seq_lens = txt_seq_lens if affect_step else baseline_txt_seq_lens

                baseline_noise_pred = None
                if (
                    layout_step
                    or pano_safe_active
                    or ((affect_step or factor_step) and affect_residual_guidance)
                ):
                    with self.transformer.cache_context("affect_base"):
                        baseline_noise_pred = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            guidance=guidance,
                            encoder_hidden_states_mask=baseline_prompt_embeds_mask,
                            encoder_hidden_states=baseline_prompt_embeds,
                            img_shapes=img_shapes,
                            txt_seq_lens=baseline_txt_seq_lens,
                            attention_kwargs=self.attention_kwargs,
                            return_dict=False,
                        )[0][:, : latents.size(1)]

                layout_controls = None
                pano_safe_controls = None
                baseline_x0 = None
                if layout_step or pano_safe_active:
                    sigma = self.scheduler.sigmas[i].to(device=latents.device, dtype=torch.float32)
                    while sigma.ndim < latents.ndim:
                        sigma = sigma.unsqueeze(-1)
                    baseline_x0 = (latents.float() - sigma * baseline_noise_pred.float()).detach()
                if layout_step:
                    layout_controls, _ = affect_layout_adapter.build_control_samples(
                        baseline_x0,
                        spatial_affect_tokens,
                        (img_shapes[0][0][1], img_shapes[0][0][2]),
                        full_sequence_length=latent_model_input.shape[1],
                        num_transformer_layers=len(self.transformer.transformer_blocks),
                        scale=float(affect_layout_scale) * float(affect_scale),
                    )
                    layout_controls = [
                        control.to(device=latent_model_input.device, dtype=latent_model_input.dtype)
                        for control in layout_controls
                    ]
                if pano_safe_active:
                    pano_safe_controls, _ = pano_safe_adapter.build_control_samples(
                        baseline_x0,
                        (img_shapes[0][0][1], img_shapes[0][0][2]),
                        full_sequence_length=latent_model_input.shape[1],
                        num_transformer_layers=len(self.transformer.transformer_blocks),
                        scale=float(pano_safe_scale),
                        progress=step_fraction,
                    )
                    if pano_safe_controls is not None:
                        pano_safe_controls = [
                            control.to(device=latent_model_input.device, dtype=latent_model_input.dtype)
                            for control in pano_safe_controls
                        ]
                active_controls = pano_safe_controls if pano_safe_controls is not None else layout_controls
                pano_safe_control_active = pano_safe_controls is not None

                # ── Conditional forward pass ───────────────────────────
                cache_name = (
                    "pano_safe"
                    if pano_safe_control_active
                    else (
                        "affect_layout"
                        if layout_step
                        else ("affect_factor" if factor_step else ("affect_cond" if affect_step else "cond"))
                    )
                )
                with self.transformer.cache_context(cache_name):
                    noise_pred = self.transformer(
                        hidden_states=latent_model_input,
                        timestep=timestep / 1000,
                        guidance=guidance,
                        encoder_hidden_states_mask=step_prompt_mask,
                        encoder_hidden_states=step_prompt_embeds,
                        img_shapes=img_shapes,
                        txt_seq_lens=step_txt_seq_lens,
                        attention_kwargs=self.attention_kwargs,
                        controlnet_block_samples=active_controls,
                        return_dict=False,
                    )[0]
                    # Slice off the output-latent portion; the transformer
                    # outputs predictions for all packed tokens (output + cond).
                    noise_pred = noise_pred[:, : latents.size(1)]

                factor_layout_step = any(
                    factor_weights.get(name, 0.0) > 0
                    for name in ("layout", "object")
                )
                factor_texture_step = any(
                    factor_weights.get(name, 0.0) > 0
                    for name in ("texture", "material_color")
                )
                residual_high_frequency_scale = (
                    1.0
                    if pano_safe_control_active or layout_step or factor_layout_step or factor_texture_step
                    else affect_high_frequency_scale
                )
                if pano_safe_control_active:
                    residual_max_ratio = pano_safe_max_residual_ratio
                elif layout_step:
                    residual_max_ratio = affect_layout_max_residual_ratio
                elif factor_layout_step:
                    residual_max_ratio = affect_factor_max_residual_ratio
                elif factor_texture_step:
                    residual_max_ratio = min(0.08, affect_factor_max_residual_ratio)
                elif factor_step:
                    residual_max_ratio = min(0.06, affect_factor_max_residual_ratio)
                else:
                    residual_max_ratio = affect_max_residual_ratio

                residual_guidance_active = (
                    (pano_safe_control_active and pano_safe_residual_guidance)
                    or ((affect_step or factor_step) and affect_residual_guidance)
                )
                if do_true_cfg:
                    # ── Unconditional forward pass ─────────────────────
                    with self.transformer.cache_context("uncond"):
                        neg_noise_pred = self.transformer(
                            hidden_states=latent_model_input,
                            timestep=timestep / 1000,
                            guidance=guidance,
                            encoder_hidden_states_mask=negative_prompt_embeds_mask,
                            encoder_hidden_states=negative_prompt_embeds,
                            img_shapes=img_shapes,
                            txt_seq_lens=negative_txt_seq_lens,
                            attention_kwargs=self.attention_kwargs,
                            return_dict=False,
                        )[0]
                    neg_noise_pred = neg_noise_pred[:, : latents.size(1)]

                    # ── Norm-rescaled true CFG ─────────────────────────
                    # Standard CFG blend: move from unconditional toward
                    # conditional by true_cfg_scale.
                    comb_pred = neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)
                    # Rescale the combined prediction so its L2 norm matches
                    # the conditional prediction's norm.  This prevents the
                    # CFG blend from amplifying the overall signal magnitude,
                    # which would otherwise cause over-saturation at high scales.
                    cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
                    noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
                    noise_pred = comb_pred * (cond_norm / noise_norm.clamp_min(1e-6))
                    if baseline_noise_pred is not None and residual_guidance_active:
                        baseline_comb = neg_noise_pred + true_cfg_scale * (
                            baseline_noise_pred - neg_noise_pred
                        )
                        baseline_cond_norm = torch.norm(
                            baseline_noise_pred, dim=-1, keepdim=True
                        )
                        baseline_comb_norm = torch.norm(
                            baseline_comb, dim=-1, keepdim=True
                        )
                        baseline_guided = baseline_comb * (
                            baseline_cond_norm / baseline_comb_norm.clamp_min(1e-6)
                        )
                        noise_pred = constrain_affect_noise_residual(
                            baseline_guided,
                            noise_pred,
                            img_shapes[0][0][1],
                            img_shapes[0][0][2],
                            high_frequency_scale=residual_high_frequency_scale,
                            max_residual_ratio=residual_max_ratio,
                        )
                elif baseline_noise_pred is not None and residual_guidance_active:
                    noise_pred = constrain_affect_noise_residual(
                        baseline_noise_pred,
                        noise_pred,
                        img_shapes[0][0][1],
                        img_shapes[0][0][2],
                        high_frequency_scale=residual_high_frequency_scale,
                        max_residual_ratio=residual_max_ratio,
                    )

                # Compute the previous noisy sample x_t -> x_t-1
                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)
                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                if i == len(timesteps) - 1 or (
                    (i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0
                ):
                    progress_bar.update()

                if XLA_AVAILABLE:
                    xm.mark_step()

        self._current_timestep = None

        # 7. Decode latents
        if output_type == "latent":
            image = latents
        else:
            # _unpack_latents converts the packed flat-sequence representation
            # back into a spatial (B, C, T, H, W) tensor.
            latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
            # Denormalize: the VAE encoder stored latents as
            #   z_norm = (z - mean) * std_inv
            # so we invert: z = z_norm / std_inv + mean.
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(
                1, self.vae.config.z_dim, 1, 1, 1
            ).to(latents.device, latents.dtype)
            latents = latents.to(self.vae.dtype)
            latents = latents / latents_std + latents_mean
            # Decode; [:, :, 0] selects the single temporal frame.
            image = self.vae.decode(latents, return_dict=False)[0][:, :, 0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return QwenImagePipelineOutput(images=image)
