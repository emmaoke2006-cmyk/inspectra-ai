"""Première heatmap PatchCore sur Bottle : une image par type de test."""

import time

import matplotlib.pyplot as plt
import torch

from defectai.backbones.feature_extractor import ResNet18FeatureExtractor
from defectai.data.mvtec import MVTecDataset, PROJECT_ROOT
from defectai.detection.memory_bank import load_memory_bank
from defectai.detection.patchcore import PatchCoreDetector
from defectai.imaging.preprocessing import IMAGENET_MEAN, IMAGENET_STD

# Ordre alphabétique du test : broken_large 0-19, broken_small 20-41,
# contamination 42-62, good 63-82
INDICES = [0, 20, 42, 63]


def to_display(image: torch.Tensor):
    """Annule la normalisation ImageNet pour afficher l'image en vraies couleurs."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (image * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def main() -> None:
    bank, _ = load_memory_bank("resnet18", "bottle")
    detector = PatchCoreDetector(ResNet18FeatureExtractor(), bank)
    test = MVTecDataset("bottle", "test")

    items, results = [], []
    for idx in INDICES:
        item = test[idx]
        start = time.perf_counter()
        scores, maps = detector.predict(item["image"].unsqueeze(0))
        elapsed = time.perf_counter() - start
        items.append(item)
        results.append((scores[0], maps[0]))

        mask = item["mask"][0].numpy() > 0
        line = f"{item['defect_type']:13}: score = {scores[0]:.2f} ({elapsed:.2f} s)"
        if mask.any():
            line += (f" | max dans le défaut = {maps[0][mask].max():.2f},"
                     f" max hors défaut = {maps[0][~mask].max():.2f}")
        print(line)

    vmax = max(m.max() for _, m in results)   # même échelle de couleur pour tous
    fig, axes = plt.subplots(len(items), 4, figsize=(14, 3.5 * len(items)))
    for row, (item, (score, amap)) in enumerate(zip(items, results)):
        image = to_display(item["image"])
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"{item['defect_type']}")
        axes[row, 1].imshow(amap, cmap="jet", vmin=0, vmax=vmax)
        axes[row, 1].set_title(f"Carte d'anomalie (score {score:.2f})")
        axes[row, 2].imshow(image)
        axes[row, 2].imshow(amap, cmap="jet", alpha=0.5, vmin=0, vmax=vmax)
        axes[row, 2].set_title("Superposition")
        axes[row, 3].imshow(item["mask"][0], cmap="gray")
        axes[row, 3].set_title("Masque réel")
    for ax in axes.ravel():
        ax.axis("off")

    out = PROJECT_ROOT / "results" / "figures" / "patchcore_bottle.png"
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"Figure enregistrée : {out}")
    plt.show()


if __name__ == "__main__":
    main()