"""Construit et sauvegarde la banque de patchs d'une catégorie."""

import time

import psutil

from defectai.backbones.feature_extractor import ResNet18FeatureExtractor
from defectai.detection.memory_bank import build_memory_bank, save_memory_bank

BACKBONE_NAME = "resnet18"
CATEGORY = "bottle"
IMAGE_SIZE = 224


def main() -> None:
    extractor = ResNet18FeatureExtractor()
    process = psutil.Process()

    start = time.perf_counter()
    bank = build_memory_bank(extractor, CATEGORY, image_size=IMAGE_SIZE)
    elapsed = time.perf_counter() - start

    folder = save_memory_bank(bank, BACKBONE_NAME, CATEGORY,
                              IMAGE_SIZE, n_images=bank.shape[0] // 784)

    size_mb = bank.numel() * bank.element_size() / 1e6
    print(f"\nBanque : {tuple(bank.shape)}  ({size_mb:.0f} Mo)")
    print(f"Temps de construction : {elapsed:.1f} s")
    print(f"RAM utilisée par le processus : {process.memory_info().rss / 1e6:.0f} Mo")
    print(f"Sauvegardée dans : {folder}")


if __name__ == "__main__":
    main()