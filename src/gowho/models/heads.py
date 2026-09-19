"""ArcFace identity head and auxiliary rank classifier."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ArcFaceHead(nn.Module):
    """Additive angular-margin classifier used for training identities."""

    def __init__(
        self,
        embedding_dim: int,
        n_classes: int,
        scale: float = 32.0,
        margin: float = 0.2,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, embedding_dim))
        nn.init.normal_(self.weight, std=0.01)
        self.scale = scale
        self.margin = margin
        self.cos_margin = math.cos(margin)
        self.sin_margin = math.sin(margin)
        # Past theta = pi - m the curve cos(theta + m) turns back upwards, so
        # the margin would reward the very worst predictions. Beyond that point
        # fall back to a monotone linear penalty (the InsightFace convention).
        self.threshold = math.cos(math.pi - margin)
        self.margin_penalty = math.sin(math.pi - margin) * margin

    def forward(
        self, embeddings: torch.Tensor, targets: torch.Tensor | None = None
    ) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        if targets is None or self.margin == 0:
            return cosine * self.scale
        sine = torch.sqrt((1.0 - cosine.square()).clamp_min(1e-7))
        phi = cosine * self.cos_margin - sine * self.sin_margin
        phi = torch.where(cosine > self.threshold, phi, cosine - self.margin_penalty)
        one_hot = F.one_hot(targets, num_classes=self.weight.shape[0]).to(cosine.dtype)
        return (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale


class RankHead(nn.Module):
    def __init__(self, embedding_dim: int, n_ranks: int = 10) -> None:
        super().__init__()
        self.linear = nn.Linear(embedding_dim, n_ranks)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.linear(embeddings)
