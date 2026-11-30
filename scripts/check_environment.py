"""Vérifie l'environnement de développement de DefectAI."""

import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import psutil

PACKAGES = ["torch", "torchvision", "numpy", "scikit-learn",
            "opencv-python", "pillow", "matplotlib", "pyyaml", "psutil", "tqdm"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BOTTLE_DIR = PROJECT_ROOT / "data" / "raw" / "mvtec_ad" / "bottle"


def check_system() -> None:
    print("=== Système ===")
    print(f"Python         : {sys.version.split()[0]}")
    print(f"OS             : {platform.system()} {platform.release()}")
    print(f"Cœurs physiques: {psutil.cpu_count(logical=False)}")
    print(f"Threads        : {psutil.cpu_count(logical=True)}")
    ram = psutil.virtual_memory()
    print(f"RAM totale     : {ram.total / 1e9:.1f} Go")
    print(f"RAM disponible : {ram.available / 1e9:.1f} Go")


def check_packages() -> None:
    print("\n=== Paquets ===")
    for name in PACKAGES:
        try:
            print(f"{name:15}: {version(name)}")
        except PackageNotFoundError:
            print(f"{name:15}: NON INSTALLÉ")


def check_torch() -> None:
    print("\n=== PyTorch ===")
    import torch

    print(f"Threads utilisés par PyTorch : {torch.get_num_threads()}")
    print(f"GPU CUDA disponible          : {torch.cuda.is_available()}")
    x = torch.rand(256, 256)
    print(f"Test de calcul matriciel     : OK (somme = {(x @ x).sum():.1f})")


def check_dataset() -> None:
    print("\n=== Dataset (bottle) ===")
    train_dir = BOTTLE_DIR / "train" / "good"
    test_dir = BOTTLE_DIR / "test"
    if not train_dir.exists() or not test_dir.exists():
        print(f"Structure attendue introuvable sous : {BOTTLE_DIR}")
        return
    print(f"Images d'entraînement (normales) : {len(list(train_dir.glob('*.png')))}")
    for sub in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        print(f"  test/{sub.name:20}: {len(list(sub.glob('*.png')))} images")


if __name__ == "__main__":
    check_system()
    check_packages()
    check_torch()
    check_dataset()