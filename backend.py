import tensorflow as tf
import numpy as np
import json
import cv2

from pathlib import Path
from functools import lru_cache


# Project folder paths
BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "plant_disease_model.keras"
CLASS_PATH = BASE_DIR / "class_names.json"


# Load trained model
@lru_cache(maxsize=1)
def load_model():

    return tf.keras.models.load_model(MODEL_PATH)


# Load class names
def load_class_names():

    with open(CLASS_PATH, "r") as file:
        return json.load(file)


# Prepare image
def preprocess_image(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    img_array = np.array(image, dtype=np.float32)

    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        img_array
    )

    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# Generate Grad-CAM
def generate_gradcam(model, img_array, class_index):

    base_model = model.get_layer("mobilenetv2_1.00_224")

    base_index = model.layers.index(base_model)

    grad_base_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            base_model.get_layer("out_relu").output,
            base_model.output
        ]
    )

    pre_base_layers = model.layers[1:base_index]
    head_layers = model.layers[base_index + 1:]

    with tf.GradientTape() as tape:

        x = img_array

        for layer in pre_base_layers:
            x = layer(x, training=False)

        conv_outputs, base_output = grad_base_model(
            x, training=False
        )

        x = base_output

        for layer in head_layers:
            x = layer(x, training=False)

        predictions = x
        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, conv_outputs)

    weights = tf.reduce_mean(gradients, axis=(1, 2))

    heatmap = tf.reduce_sum(
        weights[:, tf.newaxis, tf.newaxis, :] * conv_outputs,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap[0]

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


# Predict disease and generate Grad-CAM
def predict_disease(image):

    model = load_model()
    class_names = load_class_names()

    img_array = preprocess_image(image)

    predictions = model.predict(img_array, verbose=0)

    predicted_index = int(np.argmax(predictions[0]))

    predicted_class = class_names[predicted_index]

    confidence = float(predictions[0][predicted_index] * 100)

    # Generate heatmap
    heatmap = generate_gradcam(
        model, img_array, predicted_index
    )

    heatmap = cv2.resize(heatmap, (224, 224))

    # Convert heatmap to color
    heatmap_uint8 = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(
        heatmap_uint8, cv2.COLORMAP_JET
    )

    heatmap_color = cv2.cvtColor(
        heatmap_color, cv2.COLOR_BGR2RGB
    )

    # Create overlay
    original_array = np.array(
        image.convert("RGB").resize((224, 224))
    )

    overlay = np.uint8(
        0.4 * heatmap_color + 0.6 * original_array
    )

    return predicted_class, confidence, heatmap, overlay
