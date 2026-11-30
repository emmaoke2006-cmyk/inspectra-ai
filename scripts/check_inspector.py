"""Vérifie pipeline/inspector.py : cohérence, cache, cas limites."""

import time

from PIL import Image

from defectai.data.mvtec import DEFAULT_ROOT, list_samples
from defectai.pipeline.inspector import Inspector


def main() -> None:
    inspector = Inspector()
    test = list_samples(DEFAULT_ROOT, "bottle", "test")
    good = next(s for s in test if s.defect_type == "good")
    broken = next(s for s in test if s.defect_type == "broken_large")

    print("1. Deux images de Bottle (EfficientNetV2-S) :")
    for sample in (good, broken):
        start = time.perf_counter()
        r = inspector.inspect(Image.open(sample.image_path), "bottle", "efficientnet_v2_s")
        total = time.perf_counter() - start
        print(f"   {sample.defect_type:13}: score = {r.score:.2f}, seuil = {r.threshold:.2f}, "
              f"{r.status}, marge = {r.margin:+.0%}, "
              f"analyse = {r.ms_inference:.0f} ms (appel total {total:.1f} s)")
    print(f"   carte {r.anomaly_map.shape} {r.anomaly_map.dtype}, "
          f"image {r.image.shape} {r.image.dtype}")

    print("\n2. Image en niveaux de gris (conversion RGB) :")
    gray = Image.open(good.image_path).convert("L")
    r = inspector.inspect(gray, "bottle", "efficientnet_v2_s")
    print(f"   OK, score = {r.score:.2f}, statut = {r.status}")

    print("\n3. Changement de backbone (ResNet18) :")
    r = inspector.inspect(Image.open(broken.image_path), "bottle", "resnet18")
    print(f"   score = {r.score:.2f}, seuil = {r.threshold:.2f}, {r.status}")

    print("\n4. Cas d'erreur :")
    for category, backbone in (("bottle", "convnext_tiny"), ("grid", "resnet18")):
        try:
            inspector.inspect(Image.open(good.image_path), category, backbone)
        except (ValueError, FileNotFoundError) as e:
            print(f"   {category}/{backbone} -> {type(e).__name__} : {e}")


if __name__ == "__main__":
    main()