import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tkinter import Tk, filedialog


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "image_model" / "smartlivestock_best.keras"
CLASS_PATH = PROJECT_ROOT / "outputs" / "class_names.json"


# Load trained model
print("Loading SmartLivestock model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

print("Model loaded successfully!")


# Select an image
root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select an Animal Image",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png"),
        ("All Files", "*.*")
    ]
)

root.destroy()


if not image_path:
    print("No image selected.")
    raise SystemExit


# Preprocess image
def prepare_image(path):

    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    # Resize while maintaining aspect ratio
    image.thumbnail((224, 224))

    # Create black background
    new_image = Image.new("RGB", (224, 224), (0, 0, 0))

    # Place image at the centre
    x = (224 - image.width) // 2
    y = (224 - image.height) // 2

    new_image.paste(image, (x, y))

    # Convert to NumPy array
    image_array = np.array(new_image, dtype=np.float32)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # MobileNetV2 preprocessing
    image_array = preprocess_input(image_array)

    return image_array


# Make prediction
image_data = prepare_image(image_path)

predictions = model.predict(image_data, verbose=0)

predicted_index = np.argmax(predictions[0])
confidence = predictions[0][predicted_index] * 100

predicted_class = class_names[predicted_index]


# Display result
class_labels = {
    "healthy": "Healthy",
    "lumpy": "Lumpy Skin Disease",
    "foot-and-mouth": "Foot-and-Mouth Disease"
}

print("\n========== SMARTLIVESTOCK PREDICTION ==========")

print("Selected Image:", Path(image_path).name)

print("Predicted Result:", class_labels.get(
    predicted_class, predicted_class
))

print(f"Confidence Score: {confidence:.2f}%")

print("\nClass-wise Scores:")

for index, name in enumerate(class_names):
    label = class_labels.get(name, name)
    score = predictions[0][index] * 100

    print(f"{label}: {score:.2f}%")

print("===============================================")