
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# -------------------------------------------------
# 1. PROJECT PATHS
# -------------------------------------------------

project_root = Path(__file__).resolve().parents[2]

dataset_path = project_root / "datasets" / "images" / "split"

model_path = project_root / "models" / "image_model"
output_path = project_root / "outputs"

model_path.mkdir(parents=True, exist_ok=True)
output_path.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# 2. CONFIGURATION
# -------------------------------------------------

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

print("\nSMARTLIVESTOCK - CNN MODEL TRAINING")
print("=" * 55)


# -------------------------------------------------
# 3. LOAD DATASETS
# -------------------------------------------------

train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path / "train",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

class_names = train_ds.class_names

val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path / "validation",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_path / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

print("\nClasses:", class_names)


# -------------------------------------------------
# 4. PREPROCESS IMAGES
# -------------------------------------------------

def preprocess_images(images, labels):
    images = preprocess_input(images)
    return images, labels


AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.map(
    preprocess_images,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

val_ds = val_ds.map(
    preprocess_images,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

test_ds = test_ds.map(
    preprocess_images,
    num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)


# -------------------------------------------------
# 5. CALCULATE CLASS WEIGHTS
# -------------------------------------------------

train_labels = np.concatenate([
    labels.numpy() for _, labels in
    tf.keras.utils.image_dataset_from_directory(
        dataset_path / "train",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False
    )
])

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)

class_weights = dict(enumerate(weights))

print("\nClass weights:", class_weights)


# -------------------------------------------------
# 6. LOAD MOBILENETV2
# -------------------------------------------------

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False


# -------------------------------------------------
# 7. BUILD CLASSIFICATION MODEL
# -------------------------------------------------

inputs = layers.Input(shape=(224, 224, 3))

x = layers.RandomFlip("horizontal")(inputs)
x = layers.RandomRotation(0.05)(x)
x = layers.RandomZoom(0.10)(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = Model(inputs, outputs)


# -------------------------------------------------
# 8. COMPILE MODEL
# -------------------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# -------------------------------------------------
# 9. CALLBACKS
# -------------------------------------------------

checkpoint = ModelCheckpoint(
    model_path / "smartlivestock_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)


# -------------------------------------------------
# 10. TRAIN MODEL
# -------------------------------------------------

print("\nSTARTING MODEL TRAINING...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stopping]
)


# -------------------------------------------------
# 11. SAVE TRAINING HISTORY
# -------------------------------------------------

with open(output_path / "class_names.json", "w") as file:
    json.dump(class_names, file)

plt.figure(figsize=(10, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("SmartLivestock Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.savefig(output_path / "training_accuracy.png")
plt.close()


# -------------------------------------------------
# 12. LOAD BEST MODEL
# -------------------------------------------------

best_model = tf.keras.models.load_model(
    model_path / "smartlivestock_best.keras"
)


# -------------------------------------------------
# 13. FINAL TEST EVALUATION
# -------------------------------------------------

print("\nFINAL MODEL EVALUATION")

test_loss, test_accuracy = best_model.evaluate(test_ds)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# -------------------------------------------------
# 14. CLASSIFICATION REPORT
# -------------------------------------------------

true_labels = np.concatenate([
    labels.numpy() for _, labels in test_ds
])

predictions = best_model.predict(test_ds)

predicted_labels = np.argmax(predictions, axis=1)

print("\nCLASSIFICATION REPORT")

print(classification_report(
    true_labels,
    predicted_labels,
    target_names=class_names,
    zero_division=0
))

print("\nCONFUSION MATRIX")

print(confusion_matrix(
    true_labels,
    predicted_labels
))


print("\nMODEL TRAINING AND EVALUATION COMPLETED!")
print("Saved model:", model_path / "smartlivestock_best.keras")
print("=" * 55)
