"""Vérifie thresholding.py sur des cas à réponse connue."""

import numpy as np

from defectai.detection.thresholding import compute_threshold, decide


def main() -> None:
    # 1 à 100 : le 95e percentile (interpolé) vaut 95.05
    scores = np.arange(1, 101, dtype=float)
    print(f"1. Percentile 95 de 1..100 (attendu 95.05) : {compute_threshold(scores):.2f}")

    # Sensibilité : combien de scores extrêmes faut-il pour déplacer le seuil ?
    base = np.linspace(1.0, 1.2, 21)
    one = base.copy()
    one[-1:] = 2.0          # 1 score extrême (le plus grand)
    two = base.copy()
    two[-2:] = 2.0          # 2 scores extrêmes
    print(f"2. 21 scores calmes   : seuil = {compute_threshold(base):.3f}")
    print(f"   1 score à 2.0      : seuil = {compute_threshold(one):.3f}")
    print(f"   2 scores à 2.0     : seuil = {compute_threshold(two):.3f}")


if __name__ == "__main__":
    main()