"""Page d'accueil de DefectAI."""

import streamlit as st

st.set_page_config(page_title="DefectAI", page_icon="🔍", layout="wide")

st.title("Inspectra AI")
st.subheader("Détection et localisation d'anomalies visuelles par CNN")

st.markdown(
    """
DefectAI est un prototype d'inspection de produits industriels. Le système
apprend l'apparence **normale** d'un produit à partir d'images sans défaut,
puis détecte et localise ce qui s'en écarte sur une nouvelle image.
"""
)

st.header("Comment ça marche")
st.markdown(
    """
1. Un **CNN pré-entraîné** (gelé) décrit chaque petite zone de l'image par un vecteur.
2. Les vecteurs des images normales forment une **banque de référence**.
3. Pour une nouvelle image, chaque zone est comparée à la banque (plus proche voisin).
4. La distance donne un **score**, dont le maximum est le score de l'image.
5. Un **seuil**, calibré sur des images normales, décide : normal ou anomalie probable.
6. La **carte de chaleur** montre les zones les plus éloignées du normal.
"""
)

st.header("Périmètre du prototype")
col1, col2, col3 = st.columns(3)
col1.metric("Catégories prises en charge", "3", help="Bottle, Zipper, Cable (MVTec AD)")
col2.metric("Backbones dans l'application", "2", help="ResNet18 et EfficientNetV2-S")
col3.metric("Exécution", "CPU", help="Aucun GPU requis")

st.info(
    "Dataset : MVTec AD (Bergmann et al., CVPR 2019), licence CC BY-NC-SA 4.0 "
    "(à vérifier sur la page officielle). Usage non commercial."
)

st.header("Limites à connaître")
st.warning(
    """
- Choisissez **la bonne catégorie** : le système ne reconnaît pas le type de produit.
- Il est sensible aux conditions de prise de vue (couleur, éclairage, cadrage) :
  une photo très différente du dataset peut être signalée à tort.
- Le seuil est calibré sur une vingtaine d'images : la décision peut être instable
  quand le score est proche du seuil. La **marge** affichée aide à le voir.
- Le résultat est une **aide à la décision**, pas un verdict.
"""
)

st.caption(
    "Autres domaines (routes, bâtiments, agriculture, vidéo) : perspectives, "
    "non développées dans ce prototype."
)