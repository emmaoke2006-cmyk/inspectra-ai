"""Métriques d'évaluation : AUROC image et AUROC pixel."""

import numpy as np
from sklearn.metrics import roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUROC au niveau de l'image.

    labels : (B,)  0 = normale, 1 = anormale
    scores : (B,)  score d'anomalie de chaque image
    """
    return float(roc_auc_score(labels, scores))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    """AUROC au niveau du pixel.

    masks : (B, H, W)  valeurs 0 ou 1 (vérité terrain)
    maps  : (B, H, W)  cartes d'anomalie prédites
    """
    y_true = (masks.reshape(-1) > 0).astype(int)
    y_score = maps.reshape(-1)
    return float(roc_auc_score(y_true, y_score))