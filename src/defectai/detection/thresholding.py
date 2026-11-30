"""Seuil de décision normal / anomalie, calibré sur des images normales."""

import json
from pathlib import Path

import numpy as np

DEFAULT_PERCENTILE = 95.0


def compute_threshold(calibration_scores: np.ndarray,
                      percentile: float = DEFAULT_PERCENTILE) -> float:
    """Seuil = percentile des scores d'images normales non vues par la banque."""
    scores = np.asarray(calibration_scores, dtype=float)
    if scores.ndim != 1 or scores.size < 2:
        raise ValueError("Il faut au moins 2 scores de calibration (tableau 1D)")
    if not 0 < percentile < 100:
        raise ValueError("percentile doit être strictement entre 0 et 100")
    return float(np.percentile(scores, percentile))


def decide(score: float, threshold: float) -> str:
    """Règle de décision : score >= seuil -> anomalie probable."""
    return "anomalie probable" if score >= threshold else "normal"


def save_threshold(path: Path, threshold: float, calibration_scores: np.ndarray,
                   percentile: float = DEFAULT_PERCENTILE) -> None:
    """Enregistre le seuil et les scores qui l'ont produit."""
    info = {
        "threshold": threshold,
        "percentile": percentile,
        "n_calibration": int(len(calibration_scores)),
        "calibration_scores": [float(s) for s in calibration_scores],
    }
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_threshold(path: Path) -> dict:
    """Relit le fichier de seuil."""
    return json.loads(path.read_text(encoding="utf-8"))