"""Évalue les détecteurs de l'application (banque 90 %) avec leur seuil de calibration."""

import argparse
import csv
import gc

import numpy as np

from defectai.backbones.torchvision_models import build_extractor
from defectai.data.mvtec import PROJECT_ROOT
from defectai.detection.memory_bank import bank_dir, load_memory_bank
from defectai.detection.patchcore import PatchCoreDetector
from defectai.detection.thresholding import decide, load_threshold
from defectai.evaluation.evaluator import evaluate

APP_BACKBONES = ["resnet18", "efficientnet_v2_s"]
OUT_FILE = PROJECT_ROOT / "results" / "metrics" / "app_evaluation.csv"
COLUMNS = ["backbone", "category", "image_size", "n_bank_images",
           "image_auroc", "pixel_auroc", "ms_per_image", "ram_mb",
           "threshold", "n_good", "false_alarms", "false_alarm_rate",
           "n_anomalous", "detections", "detection_rate"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évaluation finale de l'application")
    parser.add_argument("categories", nargs="+", help="ex. bottle")
    parser.add_argument("--backbones", nargs="+", default=APP_BACKBONES,
                        choices=APP_BACKBONES)
    return parser.parse_args()


def decision_rates(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """Applique le seuil aux scores de test et compte fausses alertes / détections."""
    flagged = np.array([decide(float(s), threshold) == "anomalie probable"
                        for s in scores])
    good, anomalous = labels == 0, labels == 1
    return {
        "n_good": int(good.sum()),
        "false_alarms": int(flagged[good].sum()),
        "n_anomalous": int(anomalous.sum()),
        "detections": int(flagged[anomalous].sum()),
    }


def append_row(row: dict) -> None:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    is_new = not OUT_FILE.exists()
    with open(OUT_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    for category in args.categories:
        for name in args.backbones:
            print(f"\n##### {name} / {category} (banque app) #####")
            bank, meta = load_memory_bank(name, category, variant="app")

            threshold_file = bank_dir(name, category, "app") / "threshold.json"
            if not threshold_file.exists():
                raise FileNotFoundError(f"Seuil introuvable : {threshold_file}")
            threshold = load_threshold(threshold_file)["threshold"]

            detector = PatchCoreDetector(build_extractor(name), bank)
            result = evaluate(detector, category, image_size=meta["image_size"])
            rates = decision_rates(result.scores, result.labels, threshold)

            far = rates["false_alarms"] / rates["n_good"]
            tpr = rates["detections"] / rates["n_anomalous"]
            row = {
                "backbone": name, "category": category,
                "image_size": meta["image_size"],
                "n_bank_images": meta["n_train_images"],
                "image_auroc": f"{result.image_auroc:.4f}",
                "pixel_auroc": f"{result.pixel_auroc:.4f}",
                "ms_per_image": f"{result.ms_per_image:.0f}",
                "ram_mb": f"{result.ram_mb:.0f}",
                "threshold": f"{threshold:.4f}",
                **rates,
                "false_alarm_rate": f"{far:.4f}",
                "detection_rate": f"{tpr:.4f}",
            }
            append_row(row)

            good_scores = result.scores[result.labels == 0]
            bad_scores = result.scores[result.labels == 1]
            print(f"AUROC image {row['image_auroc']} | AUROC pixel {row['pixel_auroc']} "
                  f"| {row['ms_per_image']} ms/image")
            print(f"Seuil (calibration) : {threshold:.4f}")
            print(f"Fausses alertes : {rates['false_alarms']}/{rates['n_good']} ({far:.1%})")
            print(f"Détections      : {rates['detections']}/{rates['n_anomalous']} ({tpr:.1%})")
            print(f"Contrôle : max des 'good' = {good_scores.max():.4f}, "
                  f"min des défauts = {bad_scores.min():.4f}")
            for defect, auroc in result.auroc_by_defect.items():
                print(f"  AUROC {defect:22}: {auroc:.4f}")

            del bank, detector, result
            gc.collect()

    print(f"\nRésultats : {OUT_FILE}")


if __name__ == "__main__":
    main()