"""Construction, sauvegarde et chargement de la banque de patchs normaux."""

import json
from pathlib import Path
from defectai.data.mvtec import MVTecDataset, PROJECT_ROOT, Sample
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from defectai.backbones.feature_extractor import to_patches
from defectai.data.mvtec import MVTecDataset, PROJECT_ROOT

BANKS_DIR = PROJECT_ROOT / "models" / "memory_banks"
APP_BANKS_DIR = PROJECT_ROOT / "models" / "memory_banks_app"


def bank_dir(backbone_name: str, category: str, variant: str = "benchmark") -> Path:
    """Dossier d'une banque. variant : 'benchmark' (100 % des images) ou 'app' (90 %)."""
    if variant not in ("benchmark", "app"):
        raise ValueError(f"variant doit être 'benchmark' ou 'app', pas '{variant}'")
    root = BANKS_DIR if variant == "benchmark" else APP_BANKS_DIR
    return root / backbone_name / category


def build_memory_bank(extractor: nn.Module, category: str,
                      image_size: int = 224, batch_size: int = 8,
                      samples: list[Sample] | None = None) -> torch.Tensor:
    """Extrait les patchs des images normales d'entraînement.

    samples : si fourni, seules ces images servent à la banque
              (sinon : toutes les images de train/good).
    Retourne une matrice (N, C).
    """
    dataset = MVTecDataset(category, "train", image_size=image_size,
                           samples=samples)
    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=False, num_workers=0)

    chunks = []
    for batch in tqdm(loader, desc=f"Banque {category}"):
        fused = extractor(batch["image"])
        chunks.append(to_patches(fused))
    return torch.cat(chunks, dim=0)


def save_memory_bank(bank: torch.Tensor, backbone_name: str, category: str,
                     image_size: int, n_images: int,
                     variant: str = "benchmark",
                     calibration_images: list[str] | None = None) -> Path:
    """Enregistre la banque et ses métadonnées."""
    folder = bank_dir(backbone_name, category, variant)
    folder.mkdir(parents=True, exist_ok=True)

    torch.save(bank, folder / "bank.pt")
    meta = {
        "backbone": backbone_name,
        "category": category,
        "image_size": image_size,
        "n_train_images": n_images,
        "n_patches": bank.shape[0],
        "dim": bank.shape[1],
        "variant": variant,
    }
    if calibration_images is not None:
        meta["calibration_images"] = calibration_images
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def load_memory_bank(backbone_name: str, category: str,
                     variant: str = "benchmark") -> tuple[torch.Tensor, dict]:
    """Relit la banque et ses métadonnées depuis le disque."""
    folder = bank_dir(backbone_name, category, variant)
    bank = torch.load(folder / "bank.pt")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return bank, meta