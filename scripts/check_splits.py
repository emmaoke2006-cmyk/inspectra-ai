"""Vérifie data/splits.py : effectifs, absence de fuite, reproductibilité."""

from defectai.data.mvtec import DEFAULT_ROOT, list_samples
from defectai.data.splits import sample_names, split_train_calibration


def main() -> None:
    for category in ("bottle", "zipper", "cable"):
        samples = list_samples(DEFAULT_ROOT, category, "train")
        bank, calib = split_train_calibration(samples)
        print(f"\n{category}: total = {len(samples)}, "
              f"banque = {len(bank)}, calibration = {len(calib)}")

        overlap = set(sample_names(bank)) & set(sample_names(calib))
        print(f"  intersection banque/calibration : {len(overlap)} image(s)")

        bank2, calib2 = split_train_calibration(samples)
        print(f"  même graine, même résultat      : {sample_names(calib) == sample_names(calib2)}")

        _, calib3 = split_train_calibration(samples, seed=1)
        print(f"  graine 1, résultat identique    : {sample_names(calib) == sample_names(calib3)}")
        print(f"  5 premières images de calibration : {sample_names(calib)[:5]}")


if __name__ == "__main__":
    main()