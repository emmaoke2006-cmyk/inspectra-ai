"""Calcule le seuil de décision de chaque couple (catégorie, backbone) de l'application."""

import argparse
import gc

import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from defectai.backbones.torchvision_models import build_extractor
from defectai.data.mvtec import DEFAULT_ROOT, MVTecDataset, list_samples
from defectai.detection.memory_bank import bank_dir, load_memory_bank
from defectai.detection.patchcore import PatchCoreDetector
from defectai.detection.thresholding import compute_threshold, save_threshold

APP_BACKBONES = ["resnet18", "efficientnet_v2_s"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Seuils de l'application")
    parser.add_argument("categories", nargs="+", help="ex. bottle zipper cable")
    parser.add_argument("--backbones", nargs="+", default=APP_BACKBONES,
                        choices=APP_BACKBONES)
    return parser.parse_args()


def calibration_samples(category: str, names: list[str]):
    """Retrouve dans train/good les images dont le nom est dans `names`."""
    wanted = set(names)
    found = [s for s in list_samples(DEFAULT_ROOT, category, "train")
             if s.image_path.name in wanted]
    if len(found) != len(wanted):
        raise RuntimeError(f"{category}: {len(found)} images retrouvées "
                           f"sur {len(wanted)} attendues")
    return found


def main() -> None:
    args = parse_args()
    for category in args.categories:
        for name in args.backbones:
            bank, meta = load_memory_bank(name, category, variant="app")
            samples = calibration_samples(category, meta["calibration_images"])
            detector = PatchCoreDetector(build_extractor(name), bank)

            dataset = MVTecDataset(category, "train", image_size=meta["image_size"],
                                   samples=samples)
            loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

            scores = []
            for item in tqdm(loader, desc=f"Calibration {name}/{category}"):
                s, _ = detector.predict(item["image"])
                scores.append(s[0])
            scores = np.array(scores)

            threshold = compute_threshold(scores)
            path = bank_dir(name, category, "app") / "threshold.json"
            save_threshold(path, threshold, scores)
            print(f"  {name:18}/{category:7}: seuil = {threshold:.3f} "
                  f"(scores de calibration : min {scores.min():.3f}, "
                  f"max {scores.max():.3f}, n = {len(scores)})")

            del bank, detector
            gc.collect()


if __name__ == "__main__":
    main()