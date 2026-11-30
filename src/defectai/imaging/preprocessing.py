"""Prétraitement des images avant le passage dans le CNN."""

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(image_size: int = 224) -> transforms.Compose:
    """Construit la chaîne de prétraitement."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_image(path: Path, image_size: int = 224) -> torch.Tensor:
    """Charge une image et retourne un tenseur (3, image_size, image_size)."""
    image = Image.open(path).convert("RGB")
    return build_transform(image_size)(image)