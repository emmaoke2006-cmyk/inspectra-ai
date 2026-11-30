"""Conversion d'une carte d'anomalie en image couleur."""

import numpy as np
from matplotlib import colormaps


def heatmap_rgb(anomaly_map: np.ndarray, vmax: float) -> np.ndarray:
    """Carte (H, W) -> image couleur (H, W, 3) en uint8.

    vmax : valeur de la carte affichée en rouge foncé ; 0 est affiché en bleu foncé.
    """
    if vmax <= 0:
        raise ValueError("vmax doit être strictement positif")
    scaled = np.clip(anomaly_map / vmax, 0.0, 1.0)
    rgba = colormaps["jet"](scaled)                  # (H, W, 4), valeurs 0..1
    return (rgba[..., :3] * 255).astype(np.uint8)


def overlay(image: np.ndarray, anomaly_map: np.ndarray, vmax: float,
            alpha: float = 0.5) -> np.ndarray:
    """Superpose la heatmap à l'image (H, W, 3) uint8, avec transparence alpha."""
    if image.shape[:2] != anomaly_map.shape:
        raise ValueError("L'image et la carte doivent avoir la même taille")
    heat = heatmap_rgb(anomaly_map, vmax).astype(np.float32)
    mixed = (1.0 - alpha) * image.astype(np.float32) + alpha * heat
    return mixed.astype(np.uint8)