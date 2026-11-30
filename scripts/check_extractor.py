"""Vérifie preprocessing + feature_extractor sur quelques images de Bottle."""

import time
from pathlib import Path

import torch

from defectai.backbones.feature_extractor import ResNet18FeatureExtractor, to_patches
from defectai.imaging.preprocessing import load_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_ROOT / "data" / "raw" / "mvtec_ad" / "bottle" / "train" / "good"


def main() -> None:
    paths = sorted(TRAIN_DIR.glob("*.png"))[:4]
    batch = torch.stack([load_image(p) for p in paths])
    print(f"Lot d'images      : {tuple(batch.shape)}")

    extractor = ResNet18FeatureExtractor()
    fused = extractor(batch)
    print(f"Cartes fusionnées : {tuple(fused.shape)}")
    print(f"Patch embeddings  : {tuple(to_patches(fused).shape)}")

    # Le modèle est-il déterministe ? (même image -> mêmes nombres)
    same = torch.equal(extractor(batch[:1]), extractor(batch[:1]))
    print(f"Résultat reproductible : {same}")

    # Temps par image (1 passage d'échauffement, puis 5 mesurés)
    extractor(batch[:1])
    start = time.perf_counter()
    for _ in range(5):
        extractor(batch[:1])
    per_image = (time.perf_counter() - start) / 5
    print(f"Temps d'extraction : {per_image * 1000:.0f} ms par image")


if __name__ == "__main__":
    main()