"""Évalue ResNet18 + PatchCore sur une catégorie et enregistre les résultats."""

import csv

from defectai.backbones.feature_extractor import ResNet18FeatureExtractor
from defectai.data.mvtec import PROJECT_ROOT
from defectai.detection.memory_bank import load_memory_bank
from defectai.detection.patchcore import PatchCoreDetector
from defectai.evaluation.evaluator import evaluate

BACKBONE_NAME = "resnet18"
CATEGORY = "bottle"


def main() -> None:
    bank, meta = load_memory_bank(BACKBONE_NAME, CATEGORY)
    detector = PatchCoreDetector(ResNet18FeatureExtractor(), bank)
    result = evaluate(detector, CATEGORY, image_size=meta["image_size"])

    print(f"\n=== {BACKBONE_NAME} / {CATEGORY} ({result.n_images} images) ===")
    print(f"AUROC image : {result.image_auroc:.4f}")
    print(f"AUROC pixel : {result.pixel_auroc:.4f}")
    print(f"Temps       : {result.ms_per_image:.0f} ms par image")
    print(f"RAM         : {result.ram_mb:.0f} Mo")
    for defect, auroc in result.auroc_by_defect.items():
        print(f"  AUROC {defect:14}: {auroc:.4f}")

    out_dir = PROJECT_ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "evaluation.csv"
    is_new = not out_file.exists()
    with open(out_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["backbone", "category", "image_auroc", "pixel_auroc",
                             "ms_per_image", "ram_mb", "bank_patches"])
        writer.writerow([BACKBONE_NAME, CATEGORY, f"{result.image_auroc:.4f}",
                         f"{result.pixel_auroc:.4f}", f"{result.ms_per_image:.0f}",
                         f"{result.ram_mb:.0f}", meta["n_patches"]])
    print(f"Résultats ajoutés à : {out_file}")


if __name__ == "__main__":
    main()