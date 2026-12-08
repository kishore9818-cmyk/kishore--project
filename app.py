"""Streamlit interface for the educational brain MRI classifier."""

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "artifacts" / "brain_tumor_model.keras"
IMAGE_SIZE = (128, 128)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


@st.cache_resource(show_spinner="Loading the trained CNN...")
def load_model(model_path: str):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


st.set_page_config(page_title="Brain MRI Tumor Classifier", page_icon="🧠", layout="centered")
st.title("Brain Tumor Detection from MRI Images")
st.caption("A CNN mini project for image classification")

st.warning(
    "Educational demonstration only. This model is not a medical device and cannot "
    "diagnose, rule out, or guide treatment for a brain tumor. Always consult a qualified clinician."
)

st.markdown(
    "Upload a brain MRI image to classify it with the CNN trained for this project. "
    "The model expects two folders named `no` and `yes` when trained."
)

if not MODEL_PATH.is_file():
    st.info("A trained model is not included yet. Train it from your MRI dataset, then add the resulting model file to `artifacts/brain_tumor_model.keras`.")
    st.code("python train.py --data-dir brain_mri --epochs 5", language="bash")
    st.markdown("Dataset layout: `brain_mri/no/` and `brain_mri/yes/`, each containing MRI image files.")
    st.stop()

uploaded = st.file_uploader("Choose an MRI image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error("The image is too large. Please upload an image under 10 MB.")
        st.stop()

    try:
        image = Image.open(uploaded).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file could not be read as an image. Please try a JPG or PNG image.")
        st.stop()

    st.image(image, caption="Uploaded MRI image", use_container_width=True)

    try:
        model = load_model(str(MODEL_PATH))
        image = image.resize(IMAGE_SIZE)
        image_array = np.asarray(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)
        probability = float(np.asarray(model.predict(image_array, verbose=0)).reshape(-1)[0])
    except Exception as exc:
        st.error(f"The saved model could not be loaded: {exc}")
        st.stop()

    if probability >= 0.5:
        st.subheader("Prediction: Tumor Detected")
        st.write(f"Model score: {probability:.1%}")
    else:
        st.subheader("Prediction: No Tumor Detected")
        st.write(f"Model score for the tumor class: {probability:.1%}")

    st.caption("The score is a model output, not a clinical probability or medical finding.")
