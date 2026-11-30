"""Compte les images de chaque catégorie disponible."""

from collections import Counter

from defectai.data.mvtec import DEFAULT_ROOT, MVTecDataset


def main() -> None:
    categories = sorted(p.name for p in DEFAULT_ROOT.iterdir() if p.is_dir())
    for category in categories:
        train = MVTecDataset(category, "train")
        test = MVTecDataset(category, "test")
        counts = Counter(s.defect_type for s in test.samples)
        print(f"\n{category}: train = {len(train)}, test = {len(test)}")
        print(f"  {dict(counts)}")


if __name__ == "__main__":
    main()