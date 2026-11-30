"""Vérifie imaging/visualization.py sur une carte synthétique."""

import numpy as np

from defectai.imaging.visualization import heatmap_rgb, overlay


def main() -> None:
    image = np.full((224, 224, 3), 128, dtype=np.uint8)   # image grise uniforme
    amap = np.zeros((224, 224), dtype=np.float32)
    amap[100:120, 100:120] = 40.0                          # un carré très "anormal"

    heat = heatmap_rgb(amap, vmax=32.0)
    print(f"1. Formes : heatmap {heat.shape} {heat.dtype}")
    print(f"2. Pixel à 0     (attendu bleu foncé, ~[0 0 127])   : {heat[0, 0]}")
    print(f"3. Pixel > vmax  (attendu rouge foncé, ~[127 0 0])  : {heat[110, 110]}")

    mixed = overlay(image, amap, vmax=32.0, alpha=0.5)
    print(f"4. Superposition : {mixed.shape} {mixed.dtype}")
    print(f"   pixel de fond = {mixed[0, 0]}, pixel du carré = {mixed[110, 110]}")

    try:
        heatmap_rgb(amap, vmax=0)
    except ValueError as e:
        print(f"5. vmax = 0 -> ValueError : {e}")


if __name__ == "__main__":
    main()