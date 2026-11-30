"""Inspecte les étages de ConvNeXt-Tiny et EfficientNetV2-S (formes de sortie)."""

import torch
from torchvision import models


def show_stages(name: str, features: torch.nn.Sequential) -> None:
    x = torch.zeros(1, 3, 224, 224)
    print(f"\n=== {name} ===")
    with torch.no_grad():
        for i, stage in enumerate(features):
            x = stage(x)
            print(f"features[{i}] : {tuple(x.shape)}")


def main() -> None:
    convnext = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    show_stages("ConvNeXt-Tiny", convnext.features.eval())

    effnet = models.efficientnet_v2_s(
        weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    show_stages("EfficientNetV2-S", effnet.features.eval())


if __name__ == "__main__":
    main()