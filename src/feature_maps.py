"""
feature_maps.py
----------------
Visualizes intermediate Conv2D / MaxPooling2D activations for a single
input image, reproducing the "Glaucoma Feature Extraction" / "DR Feature
Extraction" figures from the project report (Fig. 6 and Fig. 7).

Run with:
    python -m src.feature_maps --model-path models/cnn_eye_disease_model.h5 \
        --image-path path/to/some_fundus_image.jpg
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from . import config


def build_activation_model(model: tf.keras.Model) -> tf.keras.Model:
    """Return a model whose outputs are every Conv2D / MaxPooling2D layer's activations."""
    layer_outputs = [
        layer.output for layer in model.layers
        if "conv" in layer.name or "pooling" in layer.name
    ]
    return tf.keras.models.Model(inputs=model.input, outputs=layer_outputs)


def load_and_preprocess_image(image_path: str, image_size=config.IMAGE_SIZE) -> np.ndarray:
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=image_size)
    array = tf.keras.preprocessing.image.img_to_array(img)
    return np.expand_dims(array, axis=0)


def visualize_feature_maps(model: tf.keras.Model, image_path: str,
                            output_dir: str = config.OUTPUT_DIR,
                            images_per_row: int = 16) -> None:
    os.makedirs(output_dir, exist_ok=True)

    activation_model = build_activation_model(model)
    x = load_and_preprocess_image(image_path)
    feature_maps = activation_model.predict(x)

    layer_names = [
        layer.name for layer in model.layers
        if "conv" in layer.name or "pooling" in layer.name
    ]

    for layer_name, feature_map in zip(layer_names, feature_maps):
        print(f"Feature maps for layer: {layer_name}")
        n_features = feature_map.shape[-1]
        size = feature_map.shape[1]
        n_cols = max(1, n_features // images_per_row)

        display_grid = np.zeros((size * n_cols, images_per_row * size))

        for col in range(n_cols):
            for row in range(images_per_row):
                channel_index = col * images_per_row + row
                if channel_index >= n_features:
                    continue
                channel_image = feature_map[0, :, :, channel_index]
                channel_image -= channel_image.mean()
                channel_image /= channel_image.std() + 1e-5
                channel_image *= 64
                channel_image += 128
                channel_image = np.clip(channel_image, 0, 255).astype("uint8")
                display_grid[
                    col * size:(col + 1) * size,
                    row * size:(row + 1) * size,
                ] = channel_image

        scale = 1.0 / size
        plt.figure(figsize=(scale * display_grid.shape[1], scale * display_grid.shape[0]))
        plt.title(layer_name)
        plt.grid(False)
        plt.imshow(display_grid, aspect="auto", cmap="viridis")

        out_path = os.path.join(output_dir, f"feature_map_{layer_name}.png")
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()
        print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize CNN feature maps for one image.")
    parser.add_argument("--model-path", default=config.MODEL_PATH)
    parser.add_argument("--image-path", required=True)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model_path)
    visualize_feature_maps(model, args.image_path)


if __name__ == "__main__":
    main()
