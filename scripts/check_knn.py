"""Vérifie knn_search.py : exactitude, cas limite, temps réel."""

import time

import torch

from defectai.backbones.feature_extractor import ResNet18FeatureExtractor, to_patches
from defectai.data.mvtec import MVTecDataset
from defectai.detection.knn_search import nearest_neighbor_distances
from defectai.detection.memory_bank import load_memory_bank


def main() -> None:
    bank, meta = load_memory_bank("resnet18", "bottle")
    print(f"Banque chargée : {tuple(bank.shape)}")

    # 1. Exactitude : comparaison avec torch.cdist (méthode de référence)
    queries = bank[:50] + 0.5 * torch.randn(50, bank.shape[1])
    ours = nearest_neighbor_distances(queries, bank)
    reference = torch.cdist(queries, bank).min(dim=1).values
    print(f"\n1. Écart maximal avec torch.cdist : "
          f"{(ours - reference).abs().max():.6f}")

    # 2. Cas limite : un patch qui EST dans la banque doit avoir une distance ~ 0
    exact = nearest_neighbor_distances(bank[:5], bank)
    print(f"2. Distance de patchs présents dans la banque : {exact.tolist()}")

    # 3. Image réelle : une normale du test et une anormale
    extractor = ResNet18FeatureExtractor()
    test = MVTecDataset("bottle", "test")
    print("\n3. Scores sur de vraies images (max du score des patchs) :")
    for idx in (0, 70):
        item = test[idx]
        patches = to_patches(extractor(item["image"].unsqueeze(0)))
        start = time.perf_counter()
        scores = nearest_neighbor_distances(patches, bank)
        elapsed = time.perf_counter() - start
        print(f"   {item['defect_type']:13} : max = {scores.max():.2f}, "
              f"moyenne = {scores.mean():.2f}  ({elapsed:.2f} s)")


if __name__ == "__main__":
    main()