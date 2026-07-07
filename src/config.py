"""
config.py
---------
Central place for all paths and hyperparameters used across the project.

Edit DATA_DIR to point at your local copy of the OIA-ODIR dataset.
Expected folder layout (one sub-folder per class):

    DATA_DIR/
        normal/
            img001.jpg
            img002.jpg
            ...
        glaucoma/
            ...
        diabetic_retinopathy/
            ...
        armd/
            ...

This mirrors the layout used in the original Kaggle notebook
(previously hard-coded as '/kaggle/input/oiaa-odir/oia-odir seggregate/dataset/dataset').
"""

import os

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
# Root of the dataset (override with the EYE_DATA_DIR environment variable
# if you don't want to edit this file directly).
DATA_DIR = os.environ.get("EYE_DATA_DIR", "./data/dataset")

# Where trained models get saved.
MODEL_DIR = os.environ.get("EYE_MODEL_DIR", "./models")
MODEL_PATH = os.path.join(MODEL_DIR, "cnn_eye_disease_model.h5")

# Where plots / logs / reports get written.
OUTPUT_DIR = os.environ.get("EYE_OUTPUT_DIR", "./outputs")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# ------------------------------------------------------------------
# Image / dataset settings
# ------------------------------------------------------------------
IMAGE_SIZE = (256, 256)   # (height, width) fed into the CNN
IMAGE_EXTS = ["jpeg", "jpg", "bmp", "png"]

# Split ratios applied to the batched tf.data.Dataset (must sum to ~1.0)
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.2
TEST_SPLIT = 0.1

# Class names -> index, in the order Keras' image_dataset_from_directory
# will assign them (alphabetical by default). Update this list to match
# the sub-folder names inside DATA_DIR.
CLASS_NAMES = ["armd", "diabetic_retinopathy", "glaucoma", "normal"]

# ------------------------------------------------------------------
# Training hyperparameters
# ------------------------------------------------------------------
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3   # used implicitly by the 'adam' optimizer default

for _dir in (MODEL_DIR, OUTPUT_DIR, LOG_DIR):
    os.makedirs(_dir, exist_ok=True)
