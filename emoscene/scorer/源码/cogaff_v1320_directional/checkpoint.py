# 中文说明：安全加载并严格验证 V13.20 v2 方向评价器检查点与训练报告。

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch

from .calibration import AffineCalibration
from .model import DirectionalAffectEvaluator, DirectionalEvaluatorConfig
from .objectives import FACTOR_NAMES, LABELS


CHECKPOINT_SCHEMA_V2 = "cogaff.v1320.multilabel_directional_evaluator.v2"
REPORT_SCHEMA_V2 = "cogaff.v1320.multilabel_directional_evaluator_training_report.v2"


def _validated_calibration(payload: Mapping[str, Any]) -> AffineCalibration:
    """把纯基础类型校准字段恢复为经过边界检查的张量。"""
    temperatures = [float(value) for value in payload.get("temperature", [])]
    biases = [float(value) for value in payload.get("bias", [])]
    fitted = tuple(bool(value) for value in payload.get("fitted", []))
    if len(temperatures) != len(LABELS) or len(biases) != len(LABELS) or len(fitted) != len(LABELS):
        raise ValueError("V13.20 v2 校准参数数量不等于八类")
    if any(not math.isfinite(value) or value <= 0.0 for value in temperatures):
        raise ValueError("V13.20 v2 校准温度必须为有限正数")
    if any(not math.isfinite(value) for value in biases):
        raise ValueError("V13.20 v2 校准偏置必须为有限数")
    return AffineCalibration(
        temperature=torch.tensor(temperatures, dtype=torch.float32),
        bias=torch.tensor(biases, dtype=torch.float32),
        fitted=fitted,
    )


def load_directional_checkpoint_v2(
    path: Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[DirectionalAffectEvaluator, AffineCalibration, dict[str, Any]]:
    """仅以 weights_only 安全模式加载 v2，并严格恢复匹配结构的模型。"""
    payload = torch.load(
        Path(path),
        map_location=map_location,
        weights_only=True,
    )
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA_V2:
        raise ValueError("仅支持 V13.20 v2 安全检查点；v1 架构不可静默兼容")
    if tuple(payload.get("labels") or ()) != LABELS:
        raise ValueError("V13.20 v2 检查点标签顺序漂移")
    if tuple(payload.get("factors") or ()) != FACTOR_NAMES:
        raise ValueError("V13.20 v2 检查点因子顺序漂移")
    config_payload = payload.get("model_config")
    state = payload.get("model_state_dict")
    if not isinstance(config_payload, dict) or not isinstance(state, dict):
        raise ValueError("V13.20 v2 检查点缺少模型配置或 state_dict")
    config = DirectionalEvaluatorConfig(**config_payload)
    model = DirectionalAffectEvaluator(config)
    model.load_state_dict(state, strict=True)
    model.to(map_location)
    model.eval()
    calibration = _validated_calibration(payload.get("calibration") or {})
    return model, calibration, payload


def load_training_report_v2(path: Path) -> dict[str, Any]:
    """以 JSON 安全读取 v2 报告并验证 schema 与检查点引用。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != REPORT_SCHEMA_V2:
        raise ValueError("训练报告不是 V13.20 v2 schema")
    checkpoint = payload.get("checkpoint")
    if not isinstance(checkpoint, dict) or not checkpoint.get("sha256"):
        raise ValueError("V13.20 v2 报告缺少检查点摘要")
    return payload
