# 中文说明：实现 V13.20 v2 的结构化因子、完整多标签掩码、加权软对比和双分支联合损失。

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F


LABELS = (
    "amusement",
    "awe",
    "contentment",
    "excitement",
    "anger",
    "disgust",
    "fear",
    "sadness",
)
FACTOR_NAMES = ("shared_positive", "playfulness", "arousal", "calm")
AMUSEMENT_ID = 0
CONTENTMENT_ID = 2
EXCITEMENT_ID = 3
POSITIVE_IDS = (0, 1, 2, 3)


@dataclass(frozen=True)
class DirectionalLossWeights:
    """固定 v2 方向评价器各项训练损失的相对权重。"""

    classification: float = 1.00
    factors: float = 0.50
    soft_contrastive: float = 0.08
    prototype_classification: float = 0.05
    composition: float = 0.05
    reconstruction: float = 0.10
    content_affect_cross_covariance: float = 0.02
    content_domain: float = 0.05
    affect_domain_adversary: float = 0.05


def validate_balance_contract(*, sampling_strategy: str, positive_weight_enabled: bool) -> None:
    """拒绝类别重采样与正类权重同时启用的重复校正。"""
    if sampling_strategy not in {"natural_uniform_records", "class_balanced"}:
        raise ValueError(f"未知采样策略：{sampling_strategy}")
    if sampling_strategy == "class_balanced" and bool(positive_weight_enabled):
        raise ValueError("类别重采样与 pos_weight 不得同时启用")


def compute_positive_weights(
    labels: torch.Tensor,
    known_mask: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    *,
    maximum: float = 40.0,
) -> torch.Tensor:
    """在自然样本分布上按已知标签计算唯一一次正类重加权。"""
    if labels.shape != known_mask.shape:
        raise ValueError("labels 与 known_mask 形状必须一致")
    if sample_weights is None:
        sample_weights = torch.ones(labels.shape[0], device=labels.device, dtype=torch.float32)
    if sample_weights.ndim != 1 or int(sample_weights.shape[0]) != int(labels.shape[0]):
        raise ValueError("sample_weights 必须为 [B]")
    weighted_known = known_mask.float() * sample_weights.float().unsqueeze(-1)
    positives = (labels.float() * weighted_known).sum(dim=0)
    negatives = ((1.0 - labels.float()) * weighted_known).sum(dim=0)
    return (negatives / positives.clamp_min(1.0)).clamp(1.0, float(maximum))


def build_factor_targets(
    labels: torch.Tensor,
    known_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从八类标签构造共享正向、趣味、唤醒和宁静条件监督。"""
    if labels.shape != known_mask.shape or int(labels.shape[-1]) != len(LABELS):
        raise ValueError("因子监督要求形状一致的八类 labels 与 known_mask")
    labels = labels.float()
    known = known_mask.float() > 0.5
    positive_known = labels[:, POSITIVE_IDS] * known[:, POSITIVE_IDS].float()
    has_positive = positive_known.sum(dim=-1) > 0.5
    all_positive_known = known[:, POSITIVE_IDS].all(dim=-1)

    amusement = labels[:, AMUSEMENT_ID] > 0.5
    contentment = labels[:, CONTENTMENT_ID] > 0.5
    excitement = labels[:, EXCITEMENT_ID] > 0.5
    amusement_known = known[:, AMUSEMENT_ID]
    contentment_known = known[:, CONTENTMENT_ID]
    excitement_known = known[:, EXCITEMENT_ID]

    shared_target = has_positive.float()
    shared_mask = has_positive | all_positive_known

    playfulness_target = amusement.float()
    arousal_target = excitement.float()
    calm_target = contentment.float()

    targets = torch.stack(
        (shared_target, playfulness_target, arousal_target, calm_target),
        dim=-1,
    )
    masks = torch.stack(
        (shared_mask, amusement_known, excitement_known, contentment_known),
        dim=-1,
    ).float()
    return targets, masks


def masked_binary_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    positive_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """只在明确已知位置计算带样本权重的多标签二元交叉熵。"""
    if logits.shape != targets.shape or targets.shape != mask.shape:
        raise ValueError("logits、targets 与 mask 形状必须一致")
    if sample_weights is None:
        sample_weights = torch.ones(logits.shape[0], device=logits.device, dtype=torch.float32)
    element = F.binary_cross_entropy_with_logits(
        logits.float(),
        targets.float(),
        reduction="none",
        pos_weight=None if positive_weights is None else positive_weights.float(),
    )
    weights = mask.float() * sample_weights.float().unsqueeze(-1)
    return (element * weights).sum() / weights.sum().clamp_min(1.0)


def soft_multilabel_pair_targets(
    labels: torch.Tensor,
    known_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造 known-mask 感知的软 Jaccard 目标、可靠配对掩码和置信权重。"""
    if labels.shape != known_mask.shape:
        raise ValueError("labels 与 known_mask 形状必须一致")
    labels = labels.float()
    known = known_mask.float() > 0.5
    common_known = known[:, None, :] & known[None, :, :]
    left_positive = labels[:, None, :] > 0.5
    right_positive = labels[None, :, :] > 0.5
    intersection = (left_positive & right_positive & common_known).float().sum(dim=-1)
    union = ((left_positive | right_positive) & common_known).float().sum(dim=-1)
    target = intersection / union.clamp_min(1.0)

    fully_known = known.all(dim=-1)
    definite_negative = fully_known[:, None] & fully_known[None, :] & (intersection == 0) & (union > 0)
    observed_positive = intersection > 0
    diagonal = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
    valid = (observed_positive | definite_negative) & ~diagonal
    confidence = common_known.float().mean(dim=-1) * valid.float()
    return target, valid.float(), confidence


def soft_multilabel_contrastive_loss(
    normalized_affect: torch.Tensor,
    labels: torch.Tensor,
    known_mask: torch.Tensor,
    *,
    sample_weights: torch.Tensor | None = None,
    temperature: float = 0.20,
) -> torch.Tensor:
    """拟合多标签重叠程度，并以样本权重几何均值形成对称成对权重。"""
    target, valid, confidence = soft_multilabel_pair_targets(labels, known_mask)
    if not bool((valid > 0).any()):
        return normalized_affect.new_zeros(())
    if sample_weights is None:
        sample_weights = torch.ones(
            labels.shape[0],
            device=labels.device,
            dtype=torch.float32,
        )
    if sample_weights.ndim != 1 or int(sample_weights.shape[0]) != int(labels.shape[0]):
        raise ValueError("软对比的 sample_weights 必须为 [B]")
    if bool((sample_weights < 0).any()):
        raise ValueError("软对比的 sample_weights 不得为负")
    representation = F.normalize(normalized_affect.float(), dim=-1)
    similarity_logits = (representation @ representation.transpose(0, 1)) / float(temperature)
    element = F.binary_cross_entropy_with_logits(similarity_logits, target, reduction="none")
    pair_weights = torch.sqrt(
        sample_weights.float().unsqueeze(1) * sample_weights.float().unsqueeze(0)
    )
    weights = valid * confidence.clamp_min(1.0 / float(labels.shape[-1])) * pair_weights
    return (element * weights).sum() / weights.sum().clamp_min(1.0)


def content_affect_cross_covariance(content: torch.Tensor, affect: torch.Tensor) -> torch.Tensor:
    """抑制内容分支与情感分支的批级线性泄漏。"""
    if content.ndim != 2 or affect.ndim != 2 or content.shape[0] != affect.shape[0]:
        raise ValueError("内容与情感表示必须共享批量维度")
    if int(content.shape[0]) < 2:
        return content.new_zeros(())
    centered_content = content.float() - content.float().mean(dim=0, keepdim=True)
    centered_affect = affect.float() - affect.float().mean(dim=0, keepdim=True)
    covariance = centered_content.transpose(0, 1) @ centered_affect
    covariance = covariance / float(content.shape[0] - 1)
    return covariance.square().mean()


def _weighted_vector_mean(values: torch.Tensor, sample_weights: torch.Tensor) -> torch.Tensor:
    """按样本权重计算向量或标量批均值。"""
    while sample_weights.ndim < values.ndim:
        sample_weights = sample_weights.unsqueeze(-1)
    return (values * sample_weights).sum() / sample_weights.expand_as(values).sum().clamp_min(1.0)


def directional_training_losses(
    output: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    label_positive_weights: torch.Tensor,
    factor_positive_weights: torch.Tensor,
    weights: DirectionalLossWeights | None = None,
) -> dict[str, torch.Tensor]:
    """计算自然采样下的双分支方向评价器联合目标。"""
    weights = weights or DirectionalLossWeights()
    labels = batch["labels"].float()
    known = batch["known_mask"].float()
    sample_weights = batch["sample_weights"].float()
    factors, factor_mask = build_factor_targets(labels, known)

    classification = masked_binary_cross_entropy(
        output["label_logits"],
        labels,
        known,
        sample_weights=sample_weights,
        positive_weights=label_positive_weights,
    )
    factor_loss = masked_binary_cross_entropy(
        output["factor_logits"],
        factors,
        factor_mask,
        sample_weights=sample_weights,
        positive_weights=factor_positive_weights,
    )
    contrastive = soft_multilabel_contrastive_loss(
        output["normalized_affect"],
        labels,
        known,
        sample_weights=sample_weights,
    )
    prototype_classification = masked_binary_cross_entropy(
        output["prototype_logits"],
        labels,
        known,
        sample_weights=sample_weights,
        positive_weights=label_positive_weights,
    )

    positive = labels * known
    valid_composition = positive.sum(dim=-1) > 0
    if bool(valid_composition.any()):
        target_composition = F.normalize(
            positive[valid_composition]
            @ output["normalized_label_prototypes"].detach(),
            dim=-1,
        )
        composition_per_sample = 1.0 - F.cosine_similarity(
            output["normalized_affect"][valid_composition],
            target_composition,
            dim=-1,
        )
        composition = _weighted_vector_mean(
            composition_per_sample,
            sample_weights[valid_composition],
        )
    else:
        composition = output["normalized_affect"].new_zeros(())

    reconstruction_per_sample = F.smooth_l1_loss(
        output["reconstruction"].float(),
        output["reconstruction_target"].float(),
        reduction="none",
    ).mean(dim=-1)
    reconstruction = _weighted_vector_mean(reconstruction_per_sample, sample_weights)
    cross_covariance = content_affect_cross_covariance(output["content"], output["affect"])
    content_domain_per_sample = F.cross_entropy(
        output["content_domain_logits"].float(), batch["domains"].long(), reduction="none"
    )
    affect_domain_per_sample = F.cross_entropy(
        output["affect_domain_logits"].float(), batch["domains"].long(), reduction="none"
    )
    content_domain = _weighted_vector_mean(content_domain_per_sample, sample_weights)
    affect_domain = _weighted_vector_mean(affect_domain_per_sample, sample_weights)

    total = (
        float(weights.classification) * classification
        + float(weights.factors) * factor_loss
        + float(weights.soft_contrastive) * contrastive
        + float(weights.prototype_classification) * prototype_classification
        + float(weights.composition) * composition
        + float(weights.reconstruction) * reconstruction
        + float(weights.content_affect_cross_covariance) * cross_covariance
        + float(weights.content_domain) * content_domain
        + float(weights.affect_domain_adversary) * affect_domain
    )
    return {
        "total": total,
        "classification": classification,
        "factors": factor_loss,
        "soft_contrastive": contrastive,
        "prototype_classification": prototype_classification,
        "composition": composition,
        "reconstruction": reconstruction,
        "content_affect_cross_covariance": cross_covariance,
        "content_domain": content_domain,
        "affect_domain_adversary": affect_domain,
    }
