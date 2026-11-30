"""Structures de données échangées entre le moteur d'inspection et l'interface."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InspectionResult:
    """Résultat de l'inspection d'une image.

    category      : catégorie inspectée (ex. "bottle")
    backbone      : modèle utilisé (ex. "efficientnet_v2_s")
    score         : score d'anomalie de l'image (max de la carte)
    threshold     : seuil de décision de ce couple (catégorie, backbone)
    status        : "normal" ou "anomalie probable"
    anomaly_map   : carte d'anomalie (H, W), valeurs en float32
    image         : image redimensionnée pour l'affichage (H, W, 3), uint8
    ms_inference  : durée de l'analyse en millisecondes
    """

    category: str
    backbone: str
    score: float
    threshold: float
    status: str
    anomaly_map: np.ndarray
    image: np.ndarray
    ms_inference: float

    @property
    def is_anomalous(self) -> bool:
        return self.status == "anomalie probable"

    @property
    def margin(self) -> float:
        """Écart relatif au seuil : > 0 au-dessus du seuil, < 0 en dessous."""
        return (self.score - self.threshold) / self.threshold