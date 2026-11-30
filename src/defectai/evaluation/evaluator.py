"""Évaluation d'un détecteur sur le jeu de test d'une catégorie."""

import time
from dataclasses import dataclass, field

import numpy as np
import psutil
from torch.utils.data import DataLoader
from tqdm import tqdm

from defectai.data.mvtec import MVTecDataset
from defectai.evaluation.metrics import image_auroc, pixel_auroc


@dataclass
class EvaluationResult:
    """Bilan d'une évaluation."""

    category: str
    n_images: int
    image_auroc: float
    pixel_auroc: float
    ms_per_image: float
    ram_mb: float
    auroc_by_defect: dict = field(default_factory=dict)
    scores: np.ndarray | None = None
    labels: np.ndarray | None = None


def evaluate(detector, category: str, image_size: int = 224) -> EvaluationResult:
    """Évalue `detector` sur toutes les images de test de `category`."""
    dataset = MVTecDataset(category, "test", image_size=image_size)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    process = psutil.Process()
    all_scores, all_labels, all_masks, all_maps = [], [], [], []
    defect_types, times = [], []

    for i, item in enumerate(tqdm(loader, desc=f"Test {category}")):
        start = time.perf_counter()
        scores, maps = detector.predict(item["image"])
        elapsed = time.perf_counter() - start
        if i > 0:                      # la 1re image sert d'échauffement
            times.append(elapsed)

        all_scores.append(scores[0])
        all_maps.append(maps[0].astype(np.float32))
        all_masks.append(item["mask"][0, 0].numpy().astype(np.uint8))
        all_labels.append(int(item["label"]))
        defect_types.append(item["defect_type"][0])

    scores = np.array(all_scores)
    labels = np.array(all_labels)
    defect_types = np.array(defect_types)

    auroc_by_defect = {}
    good = defect_types == "good"
    for defect in sorted(set(defect_types) - {"good"}):
        keep = good | (defect_types == defect)
        auroc_by_defect[defect] = image_auroc(labels[keep], scores[keep])

    return EvaluationResult(
        category=category,
        n_images=len(scores),
        image_auroc=image_auroc(labels, scores),
        pixel_auroc=pixel_auroc(np.stack(all_masks), np.stack(all_maps)),
        ms_per_image=1000 * float(np.mean(times)),
        ram_mb=process.memory_info().rss / 1e6,
        auroc_by_defect=auroc_by_defect,
        scores=scores,
        labels=labels,
    )