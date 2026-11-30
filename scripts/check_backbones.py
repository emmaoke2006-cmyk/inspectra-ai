"""Vérifie les extracteurs génériques : formes, équivalence avec ResNet18, temps."""

import time

import torch

from defectai.backbones.feature_extractor import ResNet18FeatureExtractor
from defectai.backbones.torchvision_models import build_extractor

NAMES = ["resnet18", "convnext_tiny", "efficientnet_v2_s"]


def main() -> None:
    x = torch.rand(2, 3, 224, 224)

    # 1. Le nouvel extracteur ResNet18 doit reproduire l'ancien exactement
    old = ResNet18FeatureExtractor()(x)
    new = build_extractor("resnet18")(x)
    print(f"1. ResNet18 ancien vs nouveau : écart max = {(old - new).abs().max():.8f}")

    # 2. Formes et temps pour chaque backbone
    print("\n2. Formes et temps d'extraction (1 image) :")
    for name in NAMES:
        extractor = build_extractor(name)
        out = extractor(x)
        assert out.shape[1] == extractor.out_channels, "dimension annoncée incorrecte"
        extractor(x[:1])                                  # échauffement
        start = time.perf_counter()
        for _ in range(5):
            extractor(x[:1])
        ms = (time.perf_counter() - start) / 5 * 1000
        print(f"   {name:18}: {tuple(out.shape)}  {ms:.0f} ms")


if __name__ == "__main__":
    main()