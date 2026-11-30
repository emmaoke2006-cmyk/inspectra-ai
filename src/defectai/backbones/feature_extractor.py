"""Extraction de patch embeddings avec un backbone ResNet18 gelé."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models


class ResNet18FeatureExtractor(nn.Module):
    """Extrait et fusionne les cartes layer2 et layer3 de ResNet18.

    Entrée  : lot d'images (B, 3, H, W)
    Sortie  : cartes fusionnées (B, 384, H/8, W/8)
    """

    out_channels = 128 + 256

    def __init__(self) -> None:
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(self.stem(x))
        f2 = self.layer2(x)
        f3 = self.layer3(f2)

        f2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)


def to_patches(fused: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B*H*W, C) : une ligne par patch."""
    b, c, h, w = fused.shape
    return fused.permute(0, 2, 3, 1).reshape(b * h * w, c)