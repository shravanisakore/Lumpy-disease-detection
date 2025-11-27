import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input, decode_predictions
from PIL import Image
import tempfile
import os

# --------------------------
# Load Models
# --------------------------
LUMPY_MODEL_PATH = "vgg16_lumpy.h5"
lumpy_model = load_model(LUMPY_MODEL_PATH)

cow_model = VGG16(weights="imagenet")

# --------------------------
# Check if Image Contains Cow
# --------------------------
def is_cow_image(img_path):
    img = Image.open(img_path).resize((224, 224))
    img = np.array(img)

    # Convert grayscale → RGB
    if len(img.shape) != 3 or img.shape[-1] != 3:
        img = np.stack((img,) * 3, axis=-1)

    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)

    preds = cow_model.predict(img)
    decoded_label = decode_predictions(preds, top=1)[0][0][1]

    cow_labels = ["cow", "ox", "bull", "calf", "water_buffalo"]
    return decoded_label.lower() in cow_labels, decoded_label

# --------------------------
# Preprocess for Lumpy Model
# --------------------------
def preprocess_image(img_path):
    img = Image.open(img_path).resize((224, 224))
    img = image.img_to_array(img) / 255.0
    return np.expand_dims(img, axis=0)

# --------------------------
# STREAMLIT UI
# --------------------------
st.set_page_config(page_title="Lumpy Skin Disease Detection", layout="centered")
st.title("🐄 Lumpy Skin Disease Detection")
st.write("Upload a cow image and the model will detect lumpy skin disease.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # Save uploaded image temporarily
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        img_path = tmp.name

    st.image(Image.open(img_path), caption="Uploaded Image", width=350)

    # STEP 1: Cow Detection
    with st.spinner("Detecting if the image contains a cow..."):
        cow_check, detected_label = is_cow_image(img_path)

    if not cow_check:
        st.error(f"❌ This is not a cow image. Detected object: *{detected_label}*")
    else:
        st.success(f"✅ Cow detected ({detected_label})")

        # STEP 2: Lumpy Disease Prediction
        with st.spinner("Analyzing image for lumpy disease..."):
            img_data = preprocess_image(img_path)
            pred = lumpy_model.predict(img_data)[0][0]

        # Results
        if pred < 0.5:
            st.error("🟥 *Lumpy Skin Detected*")
        else:
            st.success("🟩 *Normal Skin*")

        st.write(f"### Prediction Score: *{pred:.4f}*")