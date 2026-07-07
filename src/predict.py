"""
predict.py
----------
Loads a trained model and classifies a single fundus image.

Run with:
    python -m src.predict --model-path models/cnn_eye_disease_model.h5 \
        --image-path path/to/some_fundus_image.jpg
"""

import argparse

import cv2
import numpy as np
import tensorflow as tf

from . import config


def predict_image(model: tf.keras.Model, image_path: str,
                   image_size=config.IMAGE_SIZE, class_names=config.CLASS_NAMES):
    """Return (predicted_class_name, confidence, full_probability_vector)."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = tf.image.resize(img_rgb, image_size)
    batch = np.expand_dims(resized / 255.0, axis=0)

    probabilities = model.predict(batch, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_index]
    confidence = float(probabilities[predicted_index])

    return predicted_class, confidence, probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a single fundus image.")
    parser.add_argument("--model-path", default=config.MODEL_PATH)
    parser.add_argument("--image-path", required=True)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model_path)
    predicted_class, confidence, probabilities = predict_image(model, args.image_path)

    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence * 100:.2f}%")
    print("Full probability vector:")
    for name, prob in zip(config.CLASS_NAMES, probabilities):
        print(f"  {name}: {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
