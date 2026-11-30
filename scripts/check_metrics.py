"""Vérifie metrics.py sur des cas dont on connaît le résultat."""

import numpy as np

from defectai.evaluation.metrics import image_auroc, pixel_auroc


def main() -> None:
    # Exemple du cours : 3 normales, 3 anormales -> 8/9
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([1.0, 1.2, 1.1, 2.0, 1.15, 3.0])
    print(f"Image AUROC (attendu 0.8889) : {image_auroc(labels, scores):.4f}")

    # Séparation parfaite -> 1.0
    perfect = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.7])
    print(f"Séparation parfaite (attendu 1.0) : {image_auroc(labels, perfect):.4f}")

    # Scores aléatoires -> proche de 0.5
    rng = np.random.default_rng(0)
    random_scores = rng.random(1000)
    random_labels = rng.integers(0, 2, 1000)
    print(f"Scores aléatoires (attendu ~0.5) : "
          f"{image_auroc(random_labels, random_scores):.4f}")

    # Pixel : une image 2x2, un seul pixel défectueux (en bas à droite)
    mask = np.array([[[0, 0], [0, 1]]])
    good_map = np.array([[[0.1, 0.2], [0.3, 0.9]]])
    bad_map = np.array([[[0.1, 0.95], [0.3, 0.9]]])
    print(f"Pixel, carte parfaite (attendu 1.0) : {pixel_auroc(mask, good_map):.4f}")
    print(f"Pixel, un faux pic (attendu 0.6667) : {pixel_auroc(mask, bad_map):.4f}")


if __name__ == "__main__":
    main()