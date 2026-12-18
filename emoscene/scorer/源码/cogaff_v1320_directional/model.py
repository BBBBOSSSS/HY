# 中文说明：定义 V13.20 v2 内容—情感双分支、结构化情感 logits 和辅助组合原型方向评价器。

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class _GradientReverse(torch.autograd.Function):
    """前向保持数值不变，反向抑制情感分支中的室内外域信息。"""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -float(ctx.scale) * gradient, None


@dataclass(frozen=True)
class DirectionalEvaluatorConfig:
    """固定 V13.20 方向评价器的维度与正则化容量。"""

    input_dim: int = 768
    hidden_dim: int = 512
    content_dim: int = 192
    affect_dim: int = 128
    num_labels: int = 8
    num_factors: int = 4
    num_domains: int = 3
    dropout: float = 0.10
    prototype_temperature: float = 0.12


class DirectionalAffectEvaluator(nn.Module):
    """从冻结 DINO 特征学习内容分支、情感分支与可组合方向。"""

    def __init__(self, config: DirectionalEvaluatorConfig | None = None) -> None:
        super().__init__()
        self.config = config or DirectionalEvaluatorConfig()
        cfg = self.config
        if int(cfg.num_labels) != 8 or int(cfg.num_factors) != 4:
            raise ValueError("V13.20 v2 固定为八类标签与四个结构因子")
        self.input_norm = nn.LayerNorm(int(cfg.input_dim))
        self.content_encoder = nn.Sequential(
            nn.Linear(int(cfg.input_dim), int(cfg.hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(int(cfg.hidden_dim), int(cfg.content_dim)),
            nn.LayerNorm(int(cfg.content_dim)),
        )
        self.affect_encoder = nn.Sequential(
            nn.Linear(int(cfg.input_dim), int(cfg.hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(int(cfg.hidden_dim), int(cfg.affect_dim)),
            nn.LayerNorm(int(cfg.affect_dim)),
        )
        self.factor_head = nn.Linear(int(cfg.affect_dim), int(cfg.num_factors))
        self.independent_label_head = nn.Linear(int(cfg.affect_dim), 5)
        self.content_decoder = nn.Sequential(
            nn.Linear(int(cfg.content_dim), int(cfg.hidden_dim)),
            nn.GELU(),
            nn.Linear(int(cfg.hidden_dim), int(cfg.input_dim)),
        )
        self.content_domain_head = nn.Sequential(
            nn.Linear(int(cfg.content_dim), int(cfg.hidden_dim) // 2),
            nn.GELU(),
            nn.Linear(int(cfg.hidden_dim) // 2, int(cfg.num_domains)),
        )
        self.affect_domain_head = nn.Sequential(
            nn.Linear(int(cfg.affect_dim), int(cfg.hidden_dim) // 2),
            nn.GELU(),
            nn.Linear(int(cfg.hidden_dim) // 2, int(cfg.num_domains)),
        )
        self.label_prototypes = nn.Parameter(
            torch.randn(int(cfg.num_labels), int(cfg.affect_dim)) * 0.05
        )

    def forward(
        self,
        features: torch.Tensor,
        *,
        domain_adversary_scale: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """输出结构化八类 logits、四个因子、双分支表示和辅助组合原型。"""
        if features.ndim != 2 or int(features.shape[-1]) != int(self.config.input_dim):
            raise ValueError("V13.20 方向评价器输入必须为 [B,768]")
        normalized_input = self.input_norm(features.float())
        content = self.content_encoder(normalized_input)
        affect = self.affect_encoder(normalized_input)
        normalized_affect = F.normalize(affect.float(), dim=-1)
        normalized_prototypes = F.normalize(self.label_prototypes.float(), dim=-1)
        factor_logits = self.factor_head(affect)
        independent_logits = self.independent_label_head(affect)
        shared = factor_logits[:, 0]
        label_logits = torch.stack(
            (
                shared + factor_logits[:, 1],
                independent_logits[:, 0],
                shared + factor_logits[:, 3],
                shared + factor_logits[:, 2],
                independent_logits[:, 1],
                independent_logits[:, 2],
                independent_logits[:, 3],
                independent_logits[:, 4],
            ),
            dim=-1,
        )
        prototype_logits = (
            normalized_affect @ normalized_prototypes.transpose(0, 1)
        ) / float(self.config.prototype_temperature)
        predicted_weights = torch.sigmoid(label_logits)
        predicted_composition = F.normalize(
            predicted_weights @ normalized_prototypes,
            dim=-1,
        )
        reversed_affect = _GradientReverse.apply(affect, float(domain_adversary_scale))
        return {
            "label_logits": label_logits,
            "factor_logits": factor_logits,
            "independent_label_logits": independent_logits,
            "normalized_affect": normalized_affect,
            "affect": affect,
            "content": content,
            "reconstruction": self.content_decoder(content),
            "reconstruction_target": normalized_input.detach(),
            "content_domain_logits": self.content_domain_head(content),
            "affect_domain_logits": self.affect_domain_head(reversed_affect),
            "prototype_logits": prototype_logits,
            "predicted_composition_prototype": predicted_composition,
            "normalized_label_prototypes": normalized_prototypes,
        }

    def compose_label_prototypes(
        self,
        labels: torch.Tensor,
        known_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按完整多标签集合合成目标原型，并返回至少含一个正标签的有效掩码。"""
        if labels.shape != known_mask.shape or int(labels.shape[-1]) != int(self.config.num_labels):
            raise ValueError("标签与 known_mask 形状必须一致且末维等于八类")
        positive = labels.float() * known_mask.float()
        valid = positive.sum(dim=-1) > 0
        prototypes = F.normalize(self.label_prototypes.float(), dim=-1).detach()
        composition = positive @ prototypes
        composition = F.normalize(composition, dim=-1)
        return composition, valid

    def config_dict(self) -> dict[str, object]:
        """导出可序列化模型配置。"""
        return asdict(self.config)
