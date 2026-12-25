import streamlit as st
from PIL import Image

from backend import (
    load_model,
    load_class_names,
    predict_disease
)

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Tomato Plant Disease Detection")

st.write(
    "Upload a tomato leaf image to detect its health "
    "condition or possible disease."
)

st.info(
    "This application provides preliminary predictions "
    "and is not a replacement for expert diagnosis."
)


# Load model
with st.spinner("Loading trained model..."):
    load_model()

class_names = load_class_names()
st.write("Number of disease classes:", len(class_names))
st.success("Model loaded successfully!")


# Image upload
st.subheader("Upload a Tomato Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Leaf Image",
        width=350
    )

    # Run prediction
    with st.spinner("Analyzing leaf image..."):

        predicted_class, confidence, heatmap, overlay = (
            predict_disease(image)
        )

    # Display prediction
    st.subheader("Prediction Result")

    st.write("**Predicted Class:**", predicted_class)

    st.write("**Confidence:**", f"{confidence:.2f}%")

    # Display Grad-CAM
    st.subheader("Explainable AI - Grad-CAM")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            heatmap,
            caption="Grad-CAM Heatmap",
            clamp=True,
            width=300
        )

    with col2:
        st.image(
            overlay,
            caption="Grad-CAM Overlay",
            width=300
        )
