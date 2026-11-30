"""Page d'inspection : mode démonstration (dataset) et inspection libre (import)."""

import numpy as np
import streamlit as st
from PIL import Image

from defectai.data.mvtec import DEFAULT_ROOT, MVTecDataset, list_samples
from defectai.imaging.visualization import heatmap_rgb, overlay
from defectai.pipeline.inspector import Inspector

CATEGORIES = ["bottle", "zipper", "cable"]
BACKBONES = {"EfficientNetV2-S": "efficientnet_v2_s", "ResNet18": "resnet18"}
HEATMAP_SCALE = 2.0   # le rouge correspond à 2 x seuil (choix d'affichage)

st.set_page_config(page_title="Inspection - DefectAI", page_icon="🔍", layout="wide")
st.title("Inspection")


@st.cache_resource
def get_inspector() -> Inspector:
    return Inspector()


@st.cache_data
def test_samples(category: str):
    return list_samples(DEFAULT_ROOT, category, "test")


def reference_mask(sample, size: int = 224) -> np.ndarray:
    """Masque de vérité terrain (H, W) booléen, à la taille de la carte."""
    if sample.mask_path is None:
        return np.zeros((size, size), dtype=bool)
    mask = Image.open(sample.mask_path).convert("L").resize((size, size), Image.NEAREST)
    return np.array(mask) > 0


def show_result(result, mask=None) -> None:
    """Affiche score, statut, marge, images et (si fourni) masque de référence."""
    vmax = HEATMAP_SCALE * result.threshold

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score d'anomalie", f"{result.score:.2f}")
    c2.metric("Seuil (calibration)", f"{result.threshold:.2f}")
    c3.metric("Marge / seuil", f"{result.margin:+.0%}")
    c4.metric("Temps d'analyse", f"{result.ms_inference:.0f} ms")

    if result.is_anomalous:
        st.error(f"Statut : {result.status}")
    else:
        st.success(f"Statut : {result.status}")
    if abs(result.margin) < 0.15:
        st.warning("Le score est proche du seuil : la décision est peu sûre.")

    cols = st.columns(4 if mask is not None else 3)
    cols[0].image(result.image, caption="Image analysée", use_container_width=True)
    cols[1].image(heatmap_rgb(result.anomaly_map, vmax),
                  caption="Carte d'anomalie", use_container_width=True)
    cols[2].image(overlay(result.image, result.anomaly_map, vmax),
                  caption="Superposition", use_container_width=True)
    if mask is not None:
        cols[3].image(mask.astype(np.uint8) * 255, caption="Masque de référence",
                      use_container_width=True)
    st.caption(f"Rouge = {HEATMAP_SCALE:.0f} x seuil (échelle d'affichage fixée par "
               f"le seuil du couple {result.category} / {result.backbone}).")


# --- Barre latérale : choix communs ---
with st.sidebar:
    st.header("Paramètres")
    mode = st.radio("Mode", ["Démonstration (dataset)", "Inspection libre (import)"])
    category = st.selectbox("Catégorie", CATEGORIES)
    backbone_label = st.selectbox("Modèle", list(BACKBONES))
    backbone = BACKBONES[backbone_label]

inspector = get_inspector()

# --- Mode démonstration ---
if mode.startswith("Démo"):
    samples = test_samples(category)
    types = sorted({s.defect_type for s in samples})
    defect = st.selectbox("Type d'image de test", types)
    subset = [s for s in samples if s.defect_type == defect]
    index = st.slider("Image", 1, len(subset), 1)
    sample = subset[index - 1]

    st.caption(f"Fichier : {sample.image_path.name} | "
               f"vérité terrain : {'normale' if sample.label == 0 else 'anormale'}")

    if st.button("Analyser", type="primary"):
        with st.spinner("Analyse en cours..."):
            result = inspector.inspect(Image.open(sample.image_path), category, backbone)
        show_result(result, mask=reference_mask(sample))

# --- Mode inspection libre ---
else:
    st.info("Importez une photo **en couleur**, du produit de la catégorie choisie, "
            "prise dans des conditions proches de celles du dataset. "
            "Aucun masque de référence n'existe pour une image importée.")
    uploaded = st.file_uploader("Image à inspecter", type=["png", "jpg", "jpeg"])
    if uploaded is not None and st.button("Analyser", type="primary"):
        try:
            image = Image.open(uploaded)
            image.load()          # force la lecture complète (détecte un fichier corrompu)
        except Exception:
            st.error("Ce fichier n'est pas une image valide (fichier vide ou corrompu). "
                     "Importez une image PNG ou JPG.")
        else:
            with st.spinner("Analyse en cours..."):
                result = inspector.inspect(image, category, backbone)
            show_result(result, mask=None)