"""Découverte : que sort ResNet18 pour une image de Bottle ?"""

from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_ROOT / "data" / "raw" / "mvtec_ad" / "bottle" / "train" / "good" / "000.png"


def main() -> None:
    # 1. Charger ResNet18 pré-entraîné sur ImageNet
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # 2. Prétraitement
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(IMAGE_PATH).convert("RGB")
    x = preprocess(image).unsqueeze(0)
    print(f"Tenseur d'entrée : {tuple(x.shape)}")

    # 3. Passer l'image couche par couche
    with torch.no_grad():
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        print(f"layer1 : {tuple(x.shape)}")
        x = model.layer2(x)
        print(f"layer2 : {tuple(x.shape)}")
        x = model.layer3(x)
        print(f"layer3 : {tuple(x.shape)}")


if __name__ == "__main__":
    main()