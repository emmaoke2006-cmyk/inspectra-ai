"""Moteur d'inspection : façade unique appelée par l'interface."""

import gc
import time

import numpy as np
import torch
from PIL import Image

from defectai.backbones.torchvision_models import build_extractor
from defectai.detection.memory_bank import bank_dir, load_memory_bank
from defectai.detection.patchcore import PatchCoreDetector
from defectai.detection.thresholding import decide, load_threshold
from defectai.imaging.preprocessing import build_transform
from defectai.pipeline.schemas import InspectionResult

APP_BACKBONES = ("resnet18", "efficientnet_v2_s")


class Inspector:
    """Charge un couple (catégorie, backbone) et analyse des images."""

    def __init__(self) -> None:
        self._key = None
        self._detector = None
        self._threshold = None
        self._transform = None
        self._image_size = None

    def _load(self, category: str, backbone: str) -> None:
        """Charge banque, seuil et modèle si le couple demandé a changé."""
        if backbone not in APP_BACKBONES:
            raise ValueError(f"Backbone non pris en charge : '{backbone}'")
        if self._key == (category, backbone):
            return

        folder = bank_dir(backbone, category, "app")
        if not (folder / "bank.pt").exists() or not (folder / "threshold.json").exists():
            raise FileNotFoundError(
                f"Banque ou seuil introuvable pour {backbone}/{category} : {folder}")

        self._detector = None                 # libère l'ancien couple
        gc.collect()

        bank, meta = load_memory_bank(backbone, category, variant="app")
        self._threshold = load_threshold(folder / "threshold.json")["threshold"]
        self._image_size = meta["image_size"]
        self._transform = build_transform(self._image_size)
        self._detector = PatchCoreDetector(build_extractor(backbone), bank)
        self._key = (category, backbone)

    def inspect(self, image: Image.Image, category: str,
                backbone: str = "efficientnet_v2_s") -> InspectionResult:
        """Analyse une image PIL et retourne un InspectionResult."""
        self._load(category, backbone)

        rgb = image.convert("RGB")
        tensor = self._transform(rgb).unsqueeze(0)      # (1, 3, S, S)

        start = time.perf_counter()
        scores, maps = self._detector.predict(tensor)
        ms = (time.perf_counter() - start) * 1000

        score = float(scores[0])
        shown = rgb.resize((self._image_size, self._image_size))
        return InspectionResult(
            category=category,
            backbone=backbone,
            score=score,
            threshold=self._threshold,
            status=decide(score, self._threshold),
            anomaly_map=maps[0].astype(np.float32),
            image=np.array(shown, dtype=np.uint8),
            ms_inference=ms,
        )