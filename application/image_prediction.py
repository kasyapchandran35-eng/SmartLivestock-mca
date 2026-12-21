import streamlit as st
import tensorflow as tf
import numpy as np
import json

from pathlib import Path
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "image_model" / "smartlivestock_best.keras"
CLASS_PATH = PROJECT_ROOT / "outputs" / "class_names.json"


# Load model
@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_PATH, "r") as file:
        class_names = json.load(file)

    return model, class_names


model, class_names = load_model()


# Page configuration
st.set_page_config(
    page_title="SmartLivestock",
    page_icon="🐄",
    layout="centered"
)


# Title
st.title("🐄 SmartLivestock")

st.subheader("Animal Disease Prediction System")

st.write(
    "Upload a cattle image to predict whether it is Healthy, "
    "affected by Lumpy Skin Disease, or Foot-and-Mouth Disease."
)

st.info("Currently, image-based prediction supports cattle only.")


# Image upload
uploaded_file = st.file_uploader(
    "Upload a cattle image",
    type=["jpg", "jpeg", "png"]
)


# Class labels
class_labels = {
    "healthy": "Healthy",
    "lumpy": "Lumpy Skin Disease",
    "foot-and-mouth": "Foot-and-Mouth Disease"
}


# Prediction
if uploaded_file is not None:

    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")

    st.image(
        image,
        caption="Uploaded Animal Image",
        use_container_width=True
    )

    if st.button("Predict Disease"):

        # Preprocessing
        processed_image = image.copy()
        processed_image.thumbnail((224, 224))

        new_image = Image.new(
            "RGB",
            (224, 224),
            (0, 0, 0)
        )

        x = (224 - processed_image.width) // 2
        y = (224 - processed_image.height) // 2

        new_image.paste(processed_image, (x, y))

        image_array = np.array(
            new_image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        image_array = preprocess_input(image_array)

        # Model prediction
        predictions = model.predict(
            image_array,
            verbose=0
        )

        predicted_index = np.argmax(predictions[0])

        predicted_class = class_names[predicted_index]

        confidence = predictions[0][predicted_index] * 100

        # Display result
        st.success("Prediction Completed!")

        st.subheader("Prediction Result")

        st.write(
            "### " + class_labels.get(
                predicted_class,
                predicted_class
            )
        )

        st.metric(
            label="Confidence Score",
            value=f"{confidence:.2f}%"
        )

        # Display all class scores
        st.subheader("Class-wise Prediction Scores")

        for index, name in enumerate(class_names):

            label = class_labels.get(name, name)

            score = predictions[0][index] * 100

            st.write(f"{label}: {score:.2f}%")

            st.progress(float(score / 100))

        st.warning(
            "This prediction is experimental and should not "
            "replace examination by a qualified veterinarian."
        )