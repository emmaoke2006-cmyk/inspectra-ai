# DefectAI

Prototype universitaire de détection et de localisation d'anomalies visuelles
sur des produits industriels, par réseaux de neurones convolutifs (CNN).

## Principe

Un CNN pré-entraîné sur ImageNet, **gelé** (aucun entraînement), sert
d'extracteur de caractéristiques. Les vecteurs des petites zones (« patchs »)
d'images normales forment une banque de référence. Pour une nouvelle image,
chaque patch est comparé à son plus proche voisin dans la banque (approche
inspirée de PatchCore). Le score de l'image est le maximum de la carte
d'anomalie. Un seuil, calibré sur des images normales non utilisées dans la
banque, décide : « normal » ou « anomalie probable ».

## Périmètre

- Dataset : MVTec AD, catégories **Bottle, Zipper, Cable** (3 sur 15).
- Backbones comparés : ResNet18, ConvNeXt-Tiny, EfficientNetV2-S.
- Backbones dans l'application : ResNet18, EfficientNetV2-S.
- Exécution sur CPU uniquement.
- Hors périmètre actuel : LLM, RAG, agent IA, vidéo, autres domaines.

## Installation

Python 3.12 recommandé (3.14 non testé avec PyTorch).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

`requirements.txt` contient l'index PyTorch CPU : les versions `+cpu` de
`torch` et `torchvision` ne sont pas disponibles sur PyPI.

## Données

Télécharger MVTec AD sur la page officielle
(https://www.mvtec.com/research-teaching/datasets/mvtec-ad) et placer les
catégories dans :

```
data/raw/mvtec_ad/bottle/
data/raw/mvtec_ad/zipper/
data/raw/mvtec_ad/cable/
```

Les données et les banques ne sont pas versionnées.

## Utilisation

Construire les banques de l'application (90 % des images normales) puis
calculer les seuils :

```powershell
python scripts\build_app_banks.py bottle zipper cable
python scripts\compute_thresholds.py bottle zipper cable
```

Lancer l'application :

```powershell
streamlit run app\Home.py
```

Reproduire les évaluations :

```powershell
python scripts\run_benchmark.py bottle zipper cable
python scripts\evaluate_app.py bottle zipper cable
```

Les résultats sont écrits dans `results/metrics/` (`benchmark.csv`,
`app_evaluation.csv`).

## Structure

```
src/defectai/   backbones, data, detection, evaluation, imaging, pipeline
app/            interface Streamlit (Home, Inspection, Comparaison)
scripts/        banques, seuils, évaluations, vérifications
results/        métriques et figures issues d'exécutions réelles
docs/           limites et documentation
```

## Résultats et limites

Les résultats sont dans `results/metrics/` et dans la page « Comparaison » de
l'application. Les limites (seuil instable avec 21 à 24 images de calibration,
sensibilité aux conditions de prise de vue, localisation faible sur petits
défauts, temps bruités) sont détaillées dans `docs/limitations.md`.

## Source et licence du dataset

Bergmann et al., « MVTec AD: A Comprehensive Real-World Dataset for
Unsupervised Anomaly Detection », CVPR 2019. Licence : voir la page officielle
(CC BY-NC-SA 4.0, usage non commercial, à vérifier). Le dataset n'est pas
redistribué dans ce dépôt.