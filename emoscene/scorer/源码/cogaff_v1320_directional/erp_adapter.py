# 中文说明：把可微 ERP 八视角投影、DINOv2 预处理和 V13.20 v2 方向评价器连接为训练期适配器。

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .calibration import AffineCalibration
from .checkpoint import load_directional_checkpoint_v2
from .model import DirectionalAffectEvaluator


DEFAULT_EIGHT_YAWS = (
    -157.5,
    -112.5,
    -67.5,
    -22.5,
    22.5,
    67.5,
    112.5,
    157.5,
)
DINO_IMAGE_MEAN = (0.485, 0.456, 0.406)
DINO_IMAGE_STD = (0.229, 0.224, 0.225)
DEFAULT_DINO_MODEL_PATH = Path("assets/dinov2-base")


def differentiable_erp_to_perspective_views(
    erp: torch.Tensor,
    *,
    yaws_degrees: Sequence[float] = DEFAULT_EIGHT_YAWS,
    pitch_degrees: float = 0.0,
    fov_degrees: float = 90.0,
    output_size: int = 256,
    require_two_to_one: bool = True,
) -> torch.Tensor:
    """把 [B,3,H,W] ERP 可微投影为 [B,V,3,S,S]，并正确循环采样水平接缝。"""
    if erp.ndim != 4 or int(erp.shape[1]) != 3:
        raise ValueError(f"ERP 必须为 [B,3,H,W]，当前为 {tuple(erp.shape)}")
    batch, channels, height, width = (int(value) for value in erp.shape)
    if batch < 1 or height < 2 or width < 4:
        raise ValueError("ERP 批量或空间尺寸过小")
    if bool(require_two_to_one) and width != 2 * height:
        raise ValueError(f"标准 ERP 必须满足 W=2H，当前为 {width}x{height}")
    if len(yaws_degrees) < 1 or int(output_size) < 2:
        raise ValueError("透视视角数与输出尺寸必须为正")
    if not 0.0 < float(fov_degrees) < 180.0:
        raise ValueError("透视水平视场角必须位于 0 与 180 度之间")

    device = erp.device
    coordinate = (
        (torch.arange(int(output_size), device=device, dtype=torch.float32) + 0.5)
        / float(output_size)
        * 2.0
        - 1.0
    )
    yy, xx = torch.meshgrid(coordinate, coordinate, indexing="ij")
    tangent = math.tan(math.radians(float(fov_degrees)) * 0.5)
    local_x = xx * tangent
    local_y = -yy * tangent
    local_z = torch.ones_like(local_x)
    inverse_norm = torch.rsqrt(
        local_x.square() + local_y.square() + local_z.square()
    )
    local_x = local_x * inverse_norm
    local_y = local_y * inverse_norm
    local_z = local_z * inverse_norm

    pitch = math.radians(float(pitch_degrees))
    cos_pitch = math.cos(pitch)
    sin_pitch = math.sin(pitch)
    pitched_y = cos_pitch * local_y + sin_pitch * local_z
    pitched_z = -sin_pitch * local_y + cos_pitch * local_z

    grids: list[torch.Tensor] = []
    padded_width = width + 2
    for yaw_degrees in yaws_degrees:
        yaw = math.radians(float(yaw_degrees))
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        world_x = cos_yaw * local_x + sin_yaw * pitched_z
        world_z = -sin_yaw * local_x + cos_yaw * pitched_z
        longitude = torch.atan2(world_x, world_z)
        latitude = torch.asin(pitched_y.clamp(-1.0, 1.0))

        source_x = (longitude / (2.0 * math.pi) + 0.5) * float(width)
        padded_x = source_x + 1.0
        normalized_x = padded_x * (2.0 / float(padded_width - 1)) - 1.0
        normalized_y = -2.0 * latitude / math.pi
        grids.append(torch.stack((normalized_x, normalized_y), dim=-1))

    grid = torch.stack(grids, dim=0)
    view_count = len(grids)
    sampling_erp = erp.float()
    circular_erp = torch.cat(
        (sampling_erp[..., -1:], sampling_erp, sampling_erp[..., :1]),
        dim=-1,
    )
    expanded = circular_erp[:, None].expand(
        -1,
        view_count,
        -1,
        -1,
        -1,
    ).reshape(batch * view_count, channels, height, padded_width)
    expanded_grid = grid[None].expand(
        batch,
        -1,
        -1,
        -1,
        -1,
    ).reshape(batch * view_count, int(output_size), int(output_size), 2)
    views = F.grid_sample(
        expanded,
        expanded_grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return views.reshape(
        batch,
        view_count,
        channels,
        int(output_size),
        int(output_size),
    )


def differentiable_dino_preprocess(
    images: torch.Tensor,
    *,
    resize_shortest_edge: int = 256,
    crop_size: int = 224,
) -> torch.Tensor:
    """对 [N,3,H,W] 的 [0,1] RGB 张量复现 DINO 缓存的缩放、中心裁剪与归一化。"""
    if images.ndim != 4 or int(images.shape[1]) != 3:
        raise ValueError(f"DINO 输入必须为 [N,3,H,W]，当前为 {tuple(images.shape)}")
    height, width = int(images.shape[-2]), int(images.shape[-1])
    if height < 1 or width < 1:
        raise ValueError("DINO 输入空间尺寸为空")
    shortest = min(height, width)
    scale = float(resize_shortest_edge) / float(shortest)
    resized_height = max(int(round(height * scale)), int(crop_size))
    resized_width = max(int(round(width * scale)), int(crop_size))
    resized = F.interpolate(
        images.float(),
        size=(resized_height, resized_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    top = (resized_height - int(crop_size)) // 2
    left = (resized_width - int(crop_size)) // 2
    cropped = resized[
        ...,
        top : top + int(crop_size),
        left : left + int(crop_size),
    ]
    mean = cropped.new_tensor(DINO_IMAGE_MEAN).view(1, 3, 1, 1)
    std = cropped.new_tensor(DINO_IMAGE_STD).view(1, 3, 1, 1)
    return (cropped - mean) / std


def content_cosine(
    current_content_per_view: torch.Tensor,
    reference_content_per_view: torch.Tensor,
    *,
    detach_reference: bool = True,
) -> dict[str, torch.Tensor]:
    """比较同顺序多视角内容表示，返回逐视角、视角均值和池化内容余弦。"""
    if current_content_per_view.ndim != 3 or reference_content_per_view.ndim != 3:
        raise ValueError("内容余弦输入必须为 [B,V,D]")
    if current_content_per_view.shape[1:] != reference_content_per_view.shape[1:]:
        raise ValueError("当前与参考内容表示的视角数或维度不一致")
    if int(reference_content_per_view.shape[0]) not in {
        1,
        int(current_content_per_view.shape[0]),
    }:
        raise ValueError("参考内容批量必须为 1 或与当前批量一致")
    reference = (
        reference_content_per_view.detach()
        if bool(detach_reference)
        else reference_content_per_view
    )
    per_view = F.cosine_similarity(
        current_content_per_view.float(),
        reference.float(),
        dim=-1,
    )
    current_pooled = F.normalize(
        current_content_per_view.float().mean(dim=1),
        dim=-1,
    )
    reference_pooled = F.normalize(reference.float().mean(dim=1), dim=-1)
    pooled = F.cosine_similarity(current_pooled, reference_pooled, dim=-1)
    return {
        "per_view": per_view,
        "mean": per_view.mean(dim=-1),
        "pooled": pooled,
    }


class DifferentiableERPEvaluatorV1320(nn.Module):
    """冻结 DINOv2 与方向评价器权重，但保留 ERP 像素到输出的完整梯度。"""

    def __init__(
        self,
        backbone: nn.Module,
        evaluator: DirectionalAffectEvaluator,
        calibration: AffineCalibration,
        *,
        yaws_degrees: Sequence[float] = DEFAULT_EIGHT_YAWS,
        pitch_degrees: float = 0.0,
        fov_degrees: float = 90.0,
        view_size: int = 256,
        dino_resize_shortest_edge: int = 256,
        dino_crop_size: int = 224,
    ) -> None:
        super().__init__()
        if len(tuple(yaws_degrees)) != 8:
            raise ValueError("V13.20 ERP 适配器固定要求八个透视视角")
        if int(calibration.temperature.numel()) != 8 or int(calibration.bias.numel()) != 8:
            raise ValueError("V13.20 ERP 适配器要求八类校准参数")
        self.backbone = backbone
        self.evaluator = evaluator
        self.yaws_degrees = tuple(float(value) for value in yaws_degrees)
        self.pitch_degrees = float(pitch_degrees)
        self.fov_degrees = float(fov_degrees)
        self.view_size = int(view_size)
        self.dino_resize_shortest_edge = int(dino_resize_shortest_edge)
        self.dino_crop_size = int(dino_crop_size)
        self.register_buffer(
            "calibration_temperature",
            calibration.temperature.detach().float().clone(),
        )
        self.register_buffer(
            "calibration_bias",
            calibration.bias.detach().float().clone(),
        )
        self.calibration_fitted = tuple(bool(value) for value in calibration.fitted)
        self.backbone.eval().requires_grad_(False)
        self.evaluator.eval().requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "DifferentiableERPEvaluatorV1320":
        """忽略外层训练模式传播，永久保持冻结 DINO 与评价器处于 eval。"""
        super().train(False)
        return self

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        *,
        backbone: nn.Module | None = None,
        dino_model_path: Path | None = DEFAULT_DINO_MODEL_PATH,
        device: str | torch.device = "cpu",
        backbone_dtype: torch.dtype | None = None,
        local_files_only: bool = True,
        **adapter_options: Any,
    ) -> "DifferentiableERPEvaluatorV1320":
        """通过 weights_only 安全加载 v2 检查点，并加载或接收冻结 DINOv2。"""
        evaluator, calibration, _ = load_directional_checkpoint_v2(
            checkpoint_path,
            map_location="cpu",
        )
        target_device = torch.device(device)
        if backbone is None:
            if dino_model_path is None:
                raise ValueError("未注入 backbone 时必须提供本地 dino_model_path")
            from transformers import Dinov2Model

            resolved_backbone_dtype = (
                backbone_dtype
                if backbone_dtype is not None
                else (torch.bfloat16 if target_device.type == "cuda" else torch.float32)
            )
            load_options: dict[str, Any] = {
                "local_files_only": bool(local_files_only),
                "torch_dtype": resolved_backbone_dtype,
            }
            backbone = Dinov2Model.from_pretrained(
                str(Path(dino_model_path).resolve()),
                **load_options,
            )
        adapter = cls(
            backbone,
            evaluator,
            calibration,
            **adapter_options,
        )
        adapter.to(target_device)
        if backbone_dtype is not None:
            adapter.backbone.to(dtype=backbone_dtype)
        adapter.evaluator.to(dtype=torch.float32)
        adapter.eval().requires_grad_(False)
        return adapter

    def _backbone_dtype(self) -> torch.dtype:
        """读取冻结 DINO 参数 dtype；无参数测试骨干默认 float32。"""
        parameter = next(self.backbone.parameters(), None)
        if parameter is None or not parameter.is_floating_point():
            return torch.float32
        return parameter.dtype

    def forward(self, erp: torch.Tensor) -> dict[str, torch.Tensor]:
        """从 [B,3,H,W] ERP 返回八视角及均值的原始方向与校准标签输出。"""
        views = differentiable_erp_to_perspective_views(
            erp,
            yaws_degrees=self.yaws_degrees,
            pitch_degrees=self.pitch_degrees,
            fov_degrees=self.fov_degrees,
            output_size=self.view_size,
            require_two_to_one=True,
        )
        batch, view_count = int(views.shape[0]), int(views.shape[1])
        flattened = views.reshape(
            batch * view_count,
            3,
            self.view_size,
            self.view_size,
        )
        dino_pixels = differentiable_dino_preprocess(
            flattened,
            resize_shortest_edge=self.dino_resize_shortest_edge,
            crop_size=self.dino_crop_size,
        ).to(dtype=self._backbone_dtype())
        use_cuda_bfloat16 = bool(
            dino_pixels.device.type == "cuda"
            and self._backbone_dtype() == torch.bfloat16
        )
        with torch.autocast(
            device_type=dino_pixels.device.type,
            dtype=torch.bfloat16,
            enabled=use_cuda_bfloat16,
        ):
            backbone_output = self.backbone(pixel_values=dino_pixels)
        pooled = getattr(backbone_output, "pooler_output", None)
        if pooled is None:
            hidden = getattr(backbone_output, "last_hidden_state", None)
            if hidden is None:
                raise ValueError("DINO backbone 未返回 pooler_output 或 last_hidden_state")
            pooled = hidden[:, 0]
        feature = F.normalize(pooled.float(), dim=-1)
        if int(feature.shape[-1]) != int(self.evaluator.config.input_dim):
            raise ValueError(
                f"DINO 特征维度 {feature.shape[-1]} 与评价器输入维度 "
                f"{self.evaluator.config.input_dim} 不一致"
            )
        evaluator_output = self.evaluator(
            feature,
            domain_adversary_scale=0.0,
        )
        raw_label_logits = evaluator_output["label_logits"].reshape(
            batch,
            view_count,
            -1,
        )
        raw_factor_logits = evaluator_output["factor_logits"].reshape(
            batch,
            view_count,
            -1,
        )
        content_per_view = evaluator_output["content"].reshape(
            batch,
            view_count,
            -1,
        )
        affect_per_view = evaluator_output["normalized_affect"].reshape(
            batch,
            view_count,
            -1,
        )
        calibrated_logits = (
            raw_label_logits.float()
            / self.calibration_temperature.view(1, 1, -1).clamp_min(1.0e-4)
            + self.calibration_bias.view(1, 1, -1)
        )
        calibrated_probabilities = calibrated_logits.sigmoid()
        raw_factor_probabilities = raw_factor_logits.float().sigmoid()
        return {
            "raw_label_logits_per_view": raw_label_logits,
            "raw_label_logits_mean": raw_label_logits.mean(dim=1),
            "raw_factor_logits_per_view": raw_factor_logits,
            "raw_factor_logits_mean": raw_factor_logits.mean(dim=1),
            "raw_factor_probabilities_per_view": raw_factor_probabilities,
            "raw_factor_probabilities_mean": raw_factor_probabilities.mean(dim=1),
            "calibrated_label_probabilities_per_view": calibrated_probabilities,
            "calibrated_label_probabilities_mean": calibrated_probabilities.mean(dim=1),
            "content_per_view": content_per_view,
            "content_mean": F.normalize(content_per_view.mean(dim=1), dim=-1),
            "affect_per_view": affect_per_view,
            "affect_mean": F.normalize(affect_per_view.mean(dim=1), dim=-1),
            "dino_features_per_view": feature.reshape(batch, view_count, -1),
        }

    @staticmethod
    def content_cosine_from_outputs(
        current: Mapping[str, torch.Tensor],
        reference: Mapping[str, torch.Tensor],
        *,
        detach_reference: bool = True,
    ) -> dict[str, torch.Tensor]:
        """直接比较两次适配器输出中的逐视角内容表示。"""
        return content_cosine(
            current["content_per_view"],
            reference["content_per_view"],
            detach_reference=detach_reference,
        )
