"""Kisaan AI Streamlit app. Run: streamlit run app/streamlit_app.py  (models root: KISAAN_MODELS_DIR)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st
from PIL import Image

from kisaan import app_helpers as H

st.set_page_config(page_title="Kisaan AI", page_icon="🌿", layout="centered")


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
        st.write(f"**Name:** {s['name']}")
        st.write(f"**Image size:** {s['img_size']}")
        if s["threshold"] is not None:
            st.write(f"**Confidence threshold:** {s['threshold']:.2f}")
        if s["test_accuracy"] is not None:
            st.write(f"**Test accuracy:** {s['test_accuracy']:.1%}")
            st.write(f"**Test macro-F1:** {s['test_macro_f1']:.3f}")
    else:
        choice = None
    with st.expander("Supported crops"):
        for crop, conds in H.crops_and_classes().items():
            st.markdown(f"**{crop}**: " + ", ".join(conds))

st.title("Kisaan AI")
st.subheader("Seeing Crop Health Before It Spreads")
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
        (st.success if res["is_healthy"] else st.error)(f"**{res['label']}**  ·  {badge}")
        st.write(f"Crop: **{res['crop']}**  ·  Confidence: **{res['confidence']:.1%}**")
        st.subheader("Top 3")
    else:
        st.warning(res["message"])
        st.subheader("Possible matches")
    for t in res["top3"]:
        st.write(f"{t['name']}: {t['probability']:.1%}")
        st.progress(min(max(t["probability"], 0.0), 1.0))
    if res["confident"] and res["info"]:
        st.subheader("General information (not a diagnosis)")
        st.write(res["info"]["summary"])
        st.caption(f"Type: {res['info']['type']}")

footer()
