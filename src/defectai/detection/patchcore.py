"""Détecteur d'anomalies inspiré de PatchCore (banque de patchs + k-NN)."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch import nn

from defectai.backbones.feature_extractor import to_patches
from defectai.detection.knn_search import nearest_neighbor_distances


class PatchCoreDetector:
    """Calcule score et carte d'anomalie à partir d'une banque de patchs normaux.

    extractor : module qui transforme (B, 3, H, W) en (B, C, h, w)
    bank      : matrice (N, C) des patchs normaux
    sigma     : écart-type du lissage gaussien, en pixels
    """

    def __init__(self, extractor: nn.Module, bank: torch.Tensor,
                 sigma: float = 4.0) -> None:
        self.extractor = extractor
        self.bank = bank
        self.sigma = sigma

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """images : (B, 3, H, W)
        retourne : scores (B,) et cartes d'anomalie (B, H, W)
        """
        out_size = images.shape[-2:]
        maps = []
        for image in images:
            fused = self.extractor(image.unsqueeze(0))           # (1, C, h, w)
            h, w = fused.shape[-2:]
            dists = nearest_neighbor_distances(to_patches(fused), self.bank)  # (h*w,)

            grid = dists.reshape(1, 1, h, w)                     # remise en grille
            grid = F.interpolate(grid, size=out_size,
                                 mode="bilinear", align_corners=False)
            smooth = gaussian_filter(grid[0, 0].numpy(), sigma=self.sigma)
            maps.append(smooth)

        maps = np.stack(maps)                                    # (B, H, W)
        scores = maps.reshape(len(maps), -1).max(axis=1)         # (B,)
        return scores, maps