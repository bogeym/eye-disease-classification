"""
data_preprocessing.py
----------------------
Utilities for cleaning the raw fundus-image dataset and turning it into
train / validation / test tf.data.Dataset objects.

Pipeline (matches the original notebook):
    1. remove_invalid_images()  -> strip out corrupt / wrong-extension files
    2. load_dataset()           -> tf.keras.utils.image_dataset_from_directory
    3. normalize_dataset()      -> scale pixel values from [0, 255] to [0, 1]
    4. split_dataset()          -> train / val / test split
"""

import os

import cv2
import imghdr
import tensorflow as tf

from . import config


def remove_invalid_images(data_dir: str = config.DATA_DIR,
                           valid_exts=None) -> None:
    """
    Walk every class folder inside `data_dir` and delete any file that
    either fails to load with OpenCV or doesn't match an allowed
    image extension.
    """
    valid_exts = valid_exts or config.IMAGE_EXTS

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    for class_name in os.listdir(data_dir):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue

        for filename in os.listdir(class_dir):
            image_path = os.path.join(class_dir, filename)
            try:
                img = cv2.imread(image_path)
                file_type = imghdr.what(image_path)
                if img is None or file_type not in valid_exts:
                    print(f"Removing invalid image: {image_path}")
                    os.remove(image_path)
            except Exception as exc:  # noqa: BLE001
                print(f"Issue with image {image_path}: {exc}")


def load_dataset(data_dir: str = config.DATA_DIR,
                  image_size=config.IMAGE_SIZE,
                  batch_size: int = config.BATCH_SIZE) -> tf.data.Dataset:
    """Build a labeled tf.data.Dataset from a directory of class sub-folders."""
    dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        image_size=image_size,
        batch_size=batch_size,
    )
    return dataset


def normalize_dataset(dataset: tf.data.Dataset) -> tf.data.Dataset:
    """Scale pixel values from [0, 255] to [0, 1]."""
    return dataset.map(lambda x, y: (x / 255.0, y))


def split_dataset(dataset: tf.data.Dataset,
                   train_split: float = config.TRAIN_SPLIT,
                   val_split: float = config.VAL_SPLIT,
                   test_split: float = config.TEST_SPLIT):
    """
    Split a batched tf.data.Dataset into train / val / test sets by batch
    count (not by individual image), matching the original notebook logic.
    """
    total_batches = len(dataset)
    train_size = int(total_batches * train_split)
    val_size = int(total_batches * val_split) + 1
    test_size = int(total_batches * test_split) + 1

    train_ds = dataset.take(train_size)
    val_ds = dataset.skip(train_size).take(val_size)
    test_ds = dataset.skip(train_size + val_size).take(test_size)

    print(f"Total batches: {total_batches} | "
          f"train: {train_size}, val: {val_size}, test: {test_size}")

    return train_ds, val_ds, test_ds


def prepare_datasets(data_dir: str = config.DATA_DIR, clean: bool = True):
    """
    Convenience wrapper that runs the full pipeline:
    (optionally) clean invalid images -> load -> normalize -> split.
    """
    if clean:
        remove_invalid_images(data_dir)

    dataset = load_dataset(data_dir)
    dataset = normalize_dataset(dataset)
    return split_dataset(dataset)


if __name__ == "__main__":
    train_ds, val_ds, test_ds = prepare_datasets()
    print("Datasets ready.")
