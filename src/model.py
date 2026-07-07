"""
model.py
--------
Defines the custom CNN architecture used for eye-disease classification.

The project report compared 2, 3, 4 and 5 convolutional-block variants of
this network; 4 blocks gave the best validation/test trade-off
(97.32% train accuracy, 90.49% test accuracy), so that's the default here.
Pass num_conv_blocks=2/3/5 to reproduce the other experiments.
"""

from typing import Tuple

import tensorflow as tf

from . import config

# Filter counts for up to 5 stacked Conv2D blocks (16 -> 32 -> 64 -> 128 -> 256)
_CONV_FILTERS = [16, 32, 64, 128, 256]


def build_cnn_model(input_shape: Tuple[int, int, int] = (*config.IMAGE_SIZE, 3),
                     num_classes: int = len(config.CLASS_NAMES),
                     num_conv_blocks: int = 4) -> tf.keras.Model:
    """
    Build and compile the Sequential CNN classifier.

    Architecture per conv block: Conv2D(ReLU) -> MaxPooling2D
    Head: Flatten -> Dense(128, ReLU) -> Dense(64, ReLU) -> Dense(num_classes, softmax)
    """
    if not 1 <= num_conv_blocks <= len(_CONV_FILTERS):
        raise ValueError(f"num_conv_blocks must be between 1 and {len(_CONV_FILTERS)}")

    layers = [
        tf.keras.layers.Conv2D(
            _CONV_FILTERS[0], (3, 3), activation="relu", input_shape=input_shape
        ),
        tf.keras.layers.MaxPooling2D(),
    ]

    for filters in _CONV_FILTERS[1:num_conv_blocks]:
        layers.append(tf.keras.layers.Conv2D(filters, (3, 3), activation="relu"))
        layers.append(tf.keras.layers.MaxPooling2D())

    layers += [
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ]

    model = tf.keras.Sequential(layers)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    build_cnn_model().summary()
