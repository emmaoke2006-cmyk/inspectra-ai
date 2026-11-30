"""afficher, pour Bottle, une image normale, un exemple de chaque défaut, et le masque associé. Tu verras de tes yeux ce que le modèle devra détecter."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOTTLE_DIR = PROJECT_ROOT / "data" / "raw" / "mvtec_ad" / "bottle"
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"


def first_image(folder: Path) -> Path:
    """Retourne la première image PNG d'un dossier (ordre alphabétique)."""
    return sorted(folder.glob("*.png"))[0]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    defect_types = ["broken_large", "broken_small", "contamination"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    # Colonne 0 : image normale (pas de masque)
    normal_path = first_image(BOTTLE_DIR / "train" / "good")
    normal = Image.open(normal_path).convert("RGB")
    axes[0, 0].imshow(normal)
    axes[0, 0].set_title("Normale (train/good)")
    axes[1, 0].imshow(np.zeros(normal.size[::-1]), cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("Pas de défaut : masque vide")

    # Colonnes 1 à 3 : un exemple par type de défaut, avec son masque
    for col, defect in enumerate(defect_types, start=1):
        img_path = first_image(BOTTLE_DIR / "test" / defect)
        mask_path = BOTTLE_DIR / "ground_truth" / defect / f"{img_path.stem}_mask.png"

        image = Image.open(img_path).convert("RGB")
        mask = np.array(Image.open(mask_path).convert("L")) > 0

        axes[0, col].imshow(image)
        axes[0, col].set_title(defect)
        axes[1, col].imshow(mask, cmap="gray")
        axes[1, col].set_title(f"Masque ({mask.sum()} pixels défectueux)")

        print(f"{defect:14}: image {image.size}, "
              f"défaut = {100 * mask.mean():.2f} % de l'image")

    for ax in axes.ravel():
        ax.axis("off")

    fig.tight_layout()
    out_path = OUTPUT_DIR / "explore_bottle.png"
    fig.savefig(out_path, dpi=120)
    print(f"Figure enregistrée : {out_path}")
    plt.show()


if __name__ == "__main__":
    main()