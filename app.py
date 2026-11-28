"""Streamlit app: upload a leaf photo, get the disease and a Grad-CAM heatmap.

Run:  streamlit run app.py   (needs models/plant_disease_model.pt from training)
"""

from pathlib import Path

import streamlit as st
from PIL import Image

from src.gradcam import gradcam, overlay
from src.predict import MODEL_PATH, load, prepare, top_k

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")
st.title("🌿 Plant Disease Detector")
st.caption("CNN (transfer learning) trained on PlantVillage: 38 classes across 14 crops. "
           "Works best on a single leaf against a plain background.")

if not Path(MODEL_PATH).exists():
    st.error("Model not found. Train it first (see README), then put "
             "`plant_disease_model.pt` in the `models/` folder.")
    st.stop()


@st.cache_resource
def get_model():
    return load()


model, names = get_model()
file = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    preds = top_k(model, names, img)
    best, p = preds[0]

    if "healthy" in best.lower():
        st.success(f"**{best}** ({p:.0%} confident)")
    else:
        st.error(f"**{best}** ({p:.0%} confident)")
    if p < 0.6:
        st.warning("Low confidence. Try a clearer photo of a single leaf.")

    cam = gradcam(model, prepare(img))
    c1, c2 = st.columns(2)
    c1.image(img, caption="Your photo", use_container_width=True)
    c2.image(overlay(img.resize((224, 224)), cam), caption="Where the model looked (Grad-CAM)",
             use_container_width=True)

    st.markdown("**Top 3 guesses**")
    for name, q in preds:
        st.progress(q, text=f"{name}: {q:.1%}")

    st.caption("Trained on lab photos. Real field photos (mixed backgrounds, several leaves) "
               "are harder, so confirm with an agriculture expert before treating crops.")
