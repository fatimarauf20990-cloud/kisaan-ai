"""Kisaan AI Streamlit app. Run: streamlit run app/streamlit_app.py  (models root: KISAAN_MODELS_DIR)."""
import os

# oneDNN makes batch-of-1 CPU inference pathologically slow on some CPUs; must be set before TensorFlow is imported.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
from PIL import Image

from kisaan import app_helpers as H
import ui_style as T

st.set_page_config(page_title="Kisaan AI", page_icon="🌿", layout="centered")
st.markdown(T.style_tag(), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def load_predictor(model_dir: str):
    from kisaan.predict import KisaanPredictor
    return KisaanPredictor(model_dir)


def footer():
    st.divider()
    st.caption(H.DISCLAIMER)
    st.caption(H.ATTRIBUTION)


root = H.models_root()
names = H.find_models(root)

with st.sidebar:
    st.header("Model")
    if names:
        choice = st.selectbox("Model", names, index=H.default_model_index(names))
        s = H.model_summary(root / choice)
        items = [("Model", s["name"]), ("Image size", s["img_size"])]
        if s["threshold"] is not None:
            items.append(("Confidence threshold", f"{s['threshold']:.2f}"))
        if s["test_accuracy"] is not None:
            items.append(("Test accuracy", f"{s['test_accuracy']:.1%}"))
        if s["test_macro_f1"] is not None:
            items.append(("Test macro-F1", f"{s['test_macro_f1']:.3f}"))
        st.markdown(T.metrics_html(items), unsafe_allow_html=True)
    else:
        choice = None
    with st.expander("Supported crops"):
        for crop, conds in H.crops_and_classes().items():
            st.markdown(f"**{crop}**: " + ", ".join(conds))

st.markdown(T.hero_html("Seeing Crop Health Before It Spreads", "AI-assisted leaf health checks."),
            unsafe_allow_html=True)
st.title("Kisaan AI")
st.caption("Upload a photo of a crop leaf to get an AI-based guess of its condition. "
           "Results are indicative only.")

if choice is None:
    st.info(H.NO_MODEL_MESSAGE)
    footer()
    st.stop()

uploaded = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png"])
with st.expander("Or use the camera"):
    camera = st.camera_input("Take a photo")
source = uploaded or camera

if source is not None:
    try:
        image = Image.open(source)
        image.load()
    except Exception:
        st.error("Could not read this file as an image.")
        footer()
        st.stop()
    st.image(image, caption="Your image", width="stretch")
    predictor = load_predictor(str(root / choice))
    for problem in predictor.validate_image(image):
        st.warning(problem)
    with st.spinner("Analysing..."):
        res = H.format_result(predictor.predict(image, top_k=3))
    if res["confident"]:
        badge = "Healthy" if res["is_healthy"] else "Diseased / affected"
        kind = "healthy" if res["is_healthy"] else "diseased"
        st.markdown(T.result_card_html(res["label"], kind, badge, res["crop"], res["confidence"]),
                    unsafe_allow_html=True)
        title = "Top 3"
    else:
        st.warning(res["message"])
        title = "Possible matches"
    st.markdown(T.matches_card_html(title, [(t["name"], t["probability"]) for t in res["top3"]]),
                unsafe_allow_html=True)
    if res["confident"] and res["info"]:
        st.markdown(T.card_html("General information (not a diagnosis)", res["info"]["summary"],
                                f"Type: {res['info']['type']}"), unsafe_allow_html=True)

footer()
