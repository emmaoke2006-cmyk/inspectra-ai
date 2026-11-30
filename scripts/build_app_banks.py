"""Construit les banques de l'application (90 % des images normales)."""

import argparse
import gc
import time

from defectai.backbones.torchvision_models import build_extractor
from defectai.data.mvtec import DEFAULT_ROOT, list_samples
from defectai.data.splits import sample_names, split_train_calibration
from defectai.detection.memory_bank import build_memory_bank, save_memory_bank

APP_BACKBONES = ["resnet18", "efficientnet_v2_s"]
IMAGE_SIZE = 224


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Banques de l'application")
    parser.add_argument("categories", nargs="+", help="ex. bottle zipper cable")
    parser.add_argument("--backbones", nargs="+", default=APP_BACKBONES,
                        choices=APP_BACKBONES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for category in args.categories:
        samples = list_samples(DEFAULT_ROOT, category, "train")
        bank_samples, calib_samples = split_train_calibration(samples)
        print(f"\n{category}: {len(bank_samples)} images en banque, "
              f"{len(calib_samples)} en calibration")

        for name in args.backbones:
            extractor = build_extractor(name)
            start = time.perf_counter()
            bank = build_memory_bank(extractor, category, image_size=IMAGE_SIZE,
                                     samples=bank_samples)
            seconds = time.perf_counter() - start
            folder = save_memory_bank(
                bank, name, category, IMAGE_SIZE, n_images=len(bank_samples),
                variant="app", calibration_images=sample_names(calib_samples))
            print(f"  {name:18}: {tuple(bank.shape)}  {seconds:.1f} s  -> {folder}")
            del extractor, bank
            gc.collect()


if __name__ == "__main__":
    main()