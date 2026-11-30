"""Extracteurs de caractéristiques génériques pour backbones torchvision."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


class StagedFeatureExtractor(nn.Module):
    """Parcourt une liste d'étages, récupère deux sorties et les fusionne.

    stages : liste d'étages exécutés dans l'ordre
    low    : indice de l'étage à haute résolution (ex. 28x28)
    high   : indice de l'étage à plus basse résolution (ex. 14x14)
    Entrée : (B, 3, H, W)   Sortie : (B, C_low + C_high, H/8, W/8)
    """

    def __init__(self, stages: list[nn.Module], low: int, high: int,
                 out_channels: int) -> None:
        super().__init__()
        self.stages = nn.ModuleList(stages[: high + 1])
        self.low = low
        self.high = high
        self.out_channels = out_channels

        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_low = f_high = None
        for i, stage in enumerate(self.stages):
            x = stage(x)
            if i == self.low:
                f_low = x
            if i == self.high:
                f_high = x

        f_low = F.avg_pool2d(f_low, kernel_size=3, stride=1, padding=1)
        f_high = F.avg_pool2d(f_high, kernel_size=3, stride=1, padding=1)
        f_high = F.interpolate(f_high, size=f_low.shape[-2:],
                               mode="bilinear", align_corners=False)
        return torch.cat([f_low, f_high], dim=1)


def build_extractor(name: str) -> StagedFeatureExtractor:
    """Construit l'extracteur d'un backbone à partir de son nom."""
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        stages = [stem, m.layer1, m.layer2, m.layer3]
        return StagedFeatureExtractor(stages, low=2, high=3, out_channels=128 + 256)

    if name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        return StagedFeatureExtractor(list(m.features), low=3, high=5,
                                      out_channels=192 + 384)

    if name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(
            weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        return StagedFeatureExtractor(list(m.features), low=3, high=5,
                                      out_channels=64 + 160)

    raise ValueError(f"Backbone inconnu : '{name}'")