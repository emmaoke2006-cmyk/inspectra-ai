"""Vérifie le chargement structuré de Bottle."""

from collections import Counter

from torch.utils.data import DataLoader

from defectai.data.mvtec import MVTecDataset


def main() -> None:
    train = MVTecDataset("bottle", "train")
    test = MVTecDataset("bottle", "test")
    print(f"Train : {len(train)} images")
    print(f"Test  : {len(test)} images")

    counts = Counter(s.defect_type for s in test.samples)
    print(f"Répartition du test : {dict(counts)}")

    item = test[0]
    print(f"\nPremier élément de test : {item['defect_type']}, label={item['label']}")
    print(f"  image : {tuple(item['image'].shape)}")
    print(f"  mask  : {tuple(item['mask'].shape)}, "
          f"pixels défectueux = {int(item['mask'].sum())}")

    loader = DataLoader(test, batch_size=8, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    print(f"\nLot : image {tuple(batch['image'].shape)}, "
          f"mask {tuple(batch['mask'].shape)}, labels {batch['label'].tolist()}")


if __name__ == "__main__":
    main()