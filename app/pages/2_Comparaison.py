"""Page de comparaison : résultats réels lus depuis les CSV (aucun recalcul)."""

import pandas as pd
import streamlit as st

from defectai.data.mvtec import PROJECT_ROOT

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
LABELS = {"resnet18": "ResNet18", "convnext_tiny": "ConvNeXt-Tiny",
          "efficientnet_v2_s": "EfficientNetV2-S"}

st.set_page_config(page_title="Comparaison - DefectAI", page_icon="🔍", layout="wide")
st.title("Comparaison des backbones")


@st.cache_data
def read_results(filename: str):
    """Lit un CSV de résultats ; retourne None s'il n'existe pas."""
    path = METRICS_DIR / filename
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset=["backbone", "category"], keep="last")
    df["Modèle"] = df["backbone"].map(LABELS)
    return df


benchmark = read_results("benchmark.csv")
app_eval = read_results("app_evaluation.csv")
if benchmark is None or app_eval is None:
    st.error("Fichiers de résultats introuvables dans results/metrics/.")
    st.stop()

# --- Bloc 1 : étude comparative ---
st.header("1. Étude comparative (banques construites sur 100 % des images)")
category = st.selectbox("Catégorie", sorted(benchmark["category"].unique()))
subset = benchmark[benchmark["category"] == category]

table = subset[["Modèle", "image_auroc", "pixel_auroc", "ms_per_image",
                "bank_mb", "bank_dim"]].rename(columns={
    "image_auroc": "AUROC image", "pixel_auroc": "AUROC pixel",
    "ms_per_image": "ms / image", "bank_mb": "Banque (Mo)",
    "bank_dim": "Dimension"})
st.dataframe(table, hide_index=True)
if category == "bottle":
    st.caption("Sur Bottle, l'AUROC image vaut 1,0 pour les trois modèles : seul "
               "l'AUROC pixel les distingue, avec un écart inférieur à 0,01.")

# --- Bloc 2 : configuration de l'application ---
st.header("2. Configuration de l'application (banques à 90 %, seuil de calibration)")
final = app_eval.sort_values(["category", "Modèle"]).copy()
final["Fausses alertes"] = (final["false_alarms"].astype(str) + "/"
                            + final["n_good"].astype(str))
final["Détections"] = (final["detections"].astype(str) + "/"
                       + final["n_anomalous"].astype(str))
st.dataframe(final[["category", "Modèle", "image_auroc", "pixel_auroc",
                    "threshold", "Fausses alertes", "Détections",
                    "ms_per_image"]].rename(columns={
    "category": "Catégorie", "image_auroc": "AUROC image",
    "pixel_auroc": "AUROC pixel", "threshold": "Seuil",
    "ms_per_image": "ms / image"}), hide_index=True)
st.caption("Les seuils de ResNet18 et d'EfficientNetV2-S ne sont pas comparables "
           "entre eux : leurs scores n'ont pas la même échelle.")

# --- Bloc 3 : lecture honnête ---
st.header("3. Lecture des résultats")
st.markdown(
    """
**Ce que les mesures montrent**
- Dans l'étude comparative, EfficientNetV2-S a le meilleur AUROC image sur Zipper
  et Cable, avec la banque la plus légère.
- ResNet18 a le meilleur AUROC pixel sur les trois catégories.
- ConvNeXt-Tiny, le plus récent, n'est le meilleur sur aucune de ces métriques.
- Sur Bottle, tous les modèles atteignent 1,0 d'AUROC image : ce test ne les départage pas.
"""
)
st.warning(
    """
**Limites**
- Une seule exécution par cellule, 10 à 22 images par type de défaut : des écarts de
  quelques millièmes ne sont pas démontrés significatifs.
- Les temps varient d'une exécution à l'autre (état de la machine) : ils donnent un
  ordre de grandeur.
- Le seuil repose sur 21 à 24 images de calibration. Les taux de fausses alertes
  observés (jusqu'à 6/32 sur Zipper) ne sont pas une garantie de 5 %.
"""
)