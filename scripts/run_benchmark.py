"""Compare plusieurs backbones sur une ou plusieurs catégories."""

import argparse
import csv
import gc
import time

from defectai.backbones.torchvision_models import build_extractor
from defectai.data.mvtec import PROJECT_ROOT, MVTecDataset
from defectai.detection.memory_bank import (
    bank_dir, build_memory_bank, load_memory_bank, save_memory_bank)
from defectai.detection.patchcore import PatchCoreDetector
from defectai.evaluation.evaluator import evaluate

BACKBONES = ["resnet18", "convnext_tiny", "efficientnet_v2_s"]
IMAGE_SIZE = 224
OUT_FILE = PROJECT_ROOT / "results" / "metrics" / "benchmark.csv"
COLUMNS = ["backbone", "category", "image_size", "image_auroc", "pixel_auroc",
           "ms_per_image", "ram_mb", "bank_patches", "bank_dim", "bank_mb",
           "build_seconds"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PatchCore")
    parser.add_argument("categories", nargs="+", help="ex. cable zipper")
    parser.add_argument("--backbones", nargs="+", default=BACKBONES,
                        choices=BACKBONES, help="sous-ensemble de backbones")
    return parser.parse_args()


def get_bank(name: str, category: str, extractor):
    """Charge la banque si elle existe, sinon la construit et la sauvegarde."""
    if (bank_dir(name, category) / "bank.pt").exists():
        bank, _ = load_memory_bank(name, category)
        return bank, None
    start = time.perf_counter()
    bank = build_memory_bank(extractor, category, image_size=IMAGE_SIZE)
    build_seconds = time.perf_counter() - start
    n_images = len(MVTecDataset(category, "train", image_size=IMAGE_SIZE))
    save_memory_bank(bank, name, category, IMAGE_SIZE, n_images=n_images)
    return bank, build_seconds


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
            print(f"\n##### {name} / {category} #####")
            extractor = build_extractor(name)
            bank, build_s = get_bank(name, category, extractor)
            detector = PatchCoreDetector(extractor, bank)
            result = evaluate(detector, category, image_size=IMAGE_SIZE)

            row = {
                "backbone": name, "category": category, "image_size": IMAGE_SIZE,
                "image_auroc": f"{result.image_auroc:.4f}",
                "pixel_auroc": f"{result.pixel_auroc:.4f}",
                "ms_per_image": f"{result.ms_per_image:.0f}",
                "ram_mb": f"{result.ram_mb:.0f}",
                "bank_patches": bank.shape[0], "bank_dim": bank.shape[1],
                "bank_mb": f"{bank.numel() * bank.element_size() / 1e6:.0f}",
                "build_seconds": "" if build_s is None else f"{build_s:.1f}",
            }
            append_row(row)
            print({k: row[k] for k in ("image_auroc", "pixel_auroc",
                                        "ms_per_image", "bank_mb", "build_seconds")})
            for defect, auroc in result.auroc_by_defect.items():
                print(f"  AUROC {defect:22}: {auroc:.4f}")

            del extractor, bank, detector, result
            gc.collect()

    print(f"\nRésultats : {OUT_FILE}")


if __name__ == "__main__":
    main()