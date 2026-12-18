# 中文说明：实现未重采样验证集上的逐类温度—偏置拟合、Brier 与 ECE 审计。

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AffineCalibration:
    """保存逐类正温度和加性偏置。"""

    temperature: torch.Tensor
    bias: torch.Tensor
    fitted: tuple[bool, ...]

    def as_serializable(self) -> dict[str, object]:
        """导出可写入 JSON 或检查点的基础类型。"""
        return {
            "temperature": [float(value) for value in self.temperature.detach().cpu().tolist()],
            "bias": [float(value) for value in self.bias.detach().cpu().tolist()],
            "fitted": [bool(value) for value in self.fitted],
        }


def apply_affine_calibration(logits: torch.Tensor, calibration: AffineCalibration) -> torch.Tensor:
    """对末维类别逐项应用 logit/temperature+bias。"""
    if int(logits.shape[-1]) != int(calibration.temperature.numel()):
        raise ValueError("logits 类别数与校准参数不一致")
    temperature = calibration.temperature.to(device=logits.device, dtype=torch.float32)
    bias = calibration.bias.to(device=logits.device, dtype=torch.float32)
    return logits.float() / temperature.clamp_min(1.0e-4) + bias


def binary_brier_score(probabilities: torch.Tensor, targets: torch.Tensor) -> float:
    """计算二分类 Brier 分数。"""
    if probabilities.numel() == 0:
        return float("nan")
    return float((probabilities.float() - targets.float()).square().mean().item())


def expected_calibration_error(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    *,
    bins: int = 15,
) -> float:
    """用等宽概率区间计算加权期望校准误差。"""
    if probabilities.numel() == 0:
        return float("nan")
    probabilities = probabilities.float().clamp(0.0, 1.0)
    targets = targets.float()
    boundaries = torch.linspace(0.0, 1.0, int(bins) + 1, device=probabilities.device)
    bucket = torch.bucketize(probabilities, boundaries[1:-1], right=False)
    total = float(probabilities.numel())
    error = probabilities.new_zeros(())
    for index in range(int(bins)):
        selected = bucket == index
        if bool(selected.any()):
            confidence = probabilities[selected].mean()
            frequency = targets[selected].mean()
            error = error + selected.sum().float() / total * (confidence - frequency).abs()
    return float(error.item())


def fit_affine_calibration(
    logits: torch.Tensor,
    targets: torch.Tensor,
    known_mask: torch.Tensor,
    *,
    maximum_iterations: int = 80,
) -> AffineCalibration:
    """在自然验证分布上逐类拟合温度与偏置，不使用类别重加权。"""
    if logits.shape != targets.shape or targets.shape != known_mask.shape:
        raise ValueError("校准 logits、targets 与 known_mask 形状必须一致")
    class_count = int(logits.shape[-1])
    temperatures: list[float] = []
    biases: list[float] = []
    fitted: list[bool] = []
    for class_id in range(class_count):
        selected = known_mask[:, class_id] > 0.5
        current_logits = logits[selected, class_id].detach().float()
        current_targets = targets[selected, class_id].detach().float()
        has_both_classes = bool((current_targets > 0.5).any() and (current_targets < 0.5).any())
        if current_logits.numel() < 4 or not has_both_classes:
            temperatures.append(1.0)
            biases.append(0.0)
            fitted.append(False)
            continue
        log_temperature = torch.zeros((), dtype=torch.float32, requires_grad=True)
        bias = torch.zeros((), dtype=torch.float32, requires_grad=True)
        optimizer = torch.optim.LBFGS(
            (log_temperature, bias),
            lr=0.25,
            max_iter=int(maximum_iterations),
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            """计算单类无重加权校准负对数似然。"""
            optimizer.zero_grad(set_to_none=True)
            temperature = log_temperature.clamp(-4.0, 4.0).exp()
            calibrated = current_logits / temperature + bias
            loss = F.binary_cross_entropy_with_logits(calibrated, current_targets)
            loss = loss + 1.0e-5 * (log_temperature.square() + bias.square())
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            temperature_value = float(log_temperature.clamp(-4.0, 4.0).exp().item())
            bias_value = float(bias.clamp(-20.0, 20.0).item())
        temperatures.append(temperature_value)
        biases.append(bias_value)
        fitted.append(True)
    return AffineCalibration(
        temperature=torch.tensor(temperatures, dtype=torch.float32),
        bias=torch.tensor(biases, dtype=torch.float32),
        fitted=tuple(fitted),
    )


def calibration_report(
    logits: torch.Tensor,
    targets: torch.Tensor,
    known_mask: torch.Tensor,
    calibration: AffineCalibration,
    *,
    class_names: Sequence[str],
    bins: int = 15,
) -> dict[str, object]:
    """报告逐类校准前后 NLL、Brier 与 ECE。"""
    if len(class_names) != int(logits.shape[-1]):
        raise ValueError("class_names 数量与 logits 类别数不一致")
    calibrated_logits = apply_affine_calibration(logits, calibration)
    rows: dict[str, object] = {}
    before_brier: list[float] = []
    after_brier: list[float] = []
    before_ece: list[float] = []
    after_ece: list[float] = []
    for class_id, name in enumerate(class_names):
        selected = known_mask[:, class_id] > 0.5
        y = targets[selected, class_id].float()
        raw = logits[selected, class_id].float()
        calibrated = calibrated_logits[selected, class_id].float()
        raw_probability = raw.sigmoid()
        calibrated_probability = calibrated.sigmoid()
        raw_brier = binary_brier_score(raw_probability, y)
        calibrated_brier = binary_brier_score(calibrated_probability, y)
        raw_ece = expected_calibration_error(raw_probability, y, bins=int(bins))
        calibrated_ece = expected_calibration_error(calibrated_probability, y, bins=int(bins))
        rows[str(name)] = {
            "known": int(selected.sum().item()),
            "positives": int((y > 0.5).sum().item()),
            "temperature": float(calibration.temperature[class_id].item()),
            "bias": float(calibration.bias[class_id].item()),
            "fitted": bool(calibration.fitted[class_id]),
            "before": {
                "nll": float(F.binary_cross_entropy_with_logits(raw, y).item()),
                "brier": raw_brier,
                "ece": raw_ece,
            },
            "after": {
                "nll": float(F.binary_cross_entropy_with_logits(calibrated, y).item()),
                "brier": calibrated_brier,
                "ece": calibrated_ece,
            },
        }
        before_brier.append(raw_brier)
        after_brier.append(calibrated_brier)
        before_ece.append(raw_ece)
        after_ece.append(calibrated_ece)
    return {
        "per_class": rows,
        "macro": {
            "before_brier": float(sum(before_brier) / len(before_brier)),
            "after_brier": float(sum(after_brier) / len(after_brier)),
            "before_ece": float(sum(before_ece) / len(before_ece)),
            "after_ece": float(sum(after_ece) / len(after_ece)),
        },
    }
