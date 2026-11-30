"""Démo : extraire et fusionner les caractéristiques layer2 + layer3 de ResNet18."""

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_ROOT / "data" / "raw" / "mvtec_ad" / "bottle" / "train" / "good" / "000.png"
N_TRAIN_IMAGES = 209


def load_backbone() -> torch.nn.Module:
    """Charge ResNet18 pré-entraîné, en mode inférence, poids gelés."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def preprocess_image(path: Path) -> torch.Tensor:
    """Ouvre une image et la convertit en tenseur (1, 3, 224, 224) normalisé."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(path).convert("RGB")
    return transform(image).unsqueeze(0)


def extract_layers(model: torch.nn.Module, x: torch.Tensor):
    """Retourne les feature maps de layer2 et layer3."""
    with torch.no_grad():
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        x = model.layer1(x)
        f2 = model.layer2(x)
        f3 = model.layer3(f2)
    return f2, f3


def fuse_features(f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
    """Lisse, suréchantillonne layer3 et concatène : (1, 384, 28, 28)."""
    f2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
    f3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
    f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat([f2, f3], dim=1)


def to_patch_embeddings(fused: torch.Tensor) -> torch.Tensor:
    """(1, 384, 28, 28) -> (784, 384) : un vecteur par position."""
    b, c, h, w = fused.shape
    return fused.permute(0, 2, 3, 1).reshape(b * h * w, c)


def main() -> None:
    model = load_backbone()
    x = preprocess_image(IMAGE_PATH)

    f2, f3 = extract_layers(model, x)
    print(f"layer2 : {tuple(f2.shape)}")
    print(f"layer3 : {tuple(f3.shape)}")

    fused = fuse_features(f2, f3)
    print(f"Carte fusionnée : {tuple(fused.shape)}")

    patches = to_patch_embeddings(fused)
    print(f"Patch embeddings : {tuple(patches.shape)}")

    mb_per_image = patches.numel() * patches.element_size() / 1e6
    print(f"Mémoire pour 1 image : {mb_per_image:.2f} Mo")
    print(f"Estimation pour {N_TRAIN_IMAGES} images : "
          f"{mb_per_image * N_TRAIN_IMAGES:.0f} Mo "
          f"({patches.shape[0] * N_TRAIN_IMAGES} vecteurs)")


if __name__ == "__main__":
    main()