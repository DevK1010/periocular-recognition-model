from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _build_backbone(name: str) -> Tuple[nn.Module, int]:
    if name == "mobilenet_v3_small":
        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        feature_dim = backbone.classifier[0].in_features
        backbone.classifier = nn.Identity()
        return backbone, feature_dim

    if name == "resnet18":
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        return backbone, feature_dim

    raise ValueError(f"Unsupported backbone: {name}")


class PeriocularEncoder(nn.Module):
    """Maps periocular crops to L2-normalized embedding vectors."""

    def __init__(self, backbone: str = "mobilenet_v3_small", embedding_dim: int = 512) -> None:
        super().__init__()
        self.backbone, feature_dim = _build_backbone(backbone)
        self.head = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        if features.ndim > 2:
            features = torch.flatten(features, 1)
        embeddings = self.head(features)
        return F.normalize(embeddings, p=2, dim=1)


class ArcFaceLoss(nn.Module):
    """Additive angular margin loss for metric learning."""

    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 30.0, margin: float = 0.4) -> None:
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        theta = torch.acos(cosine)
        target_logits = torch.cos(theta + self.margin)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        logits = cosine * (1.0 - one_hot) + target_logits * one_hot
        logits *= self.scale
        return F.cross_entropy(logits, labels)


class PeriocularRecognizer(nn.Module):
    """Encoder plus ArcFace classifier used during training."""

    def __init__(
        self,
        num_classes: int,
        backbone: str = "mobilenet_v3_small",
        embedding_dim: int = 512,
        scale: float = 30.0,
        margin: float = 0.4,
    ) -> None:
        super().__init__()
        self.encoder = PeriocularEncoder(backbone=backbone, embedding_dim=embedding_dim)
        self.arcface = ArcFaceLoss(
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            scale=scale,
            margin=margin,
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.encoder(x)
        loss = self.arcface(embeddings, labels)
        return embeddings, loss

    @torch.no_grad()
    def predict_embedding(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.encoder(x)
