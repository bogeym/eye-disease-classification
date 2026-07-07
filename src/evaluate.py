"""
evaluate.py
-----------
Loads a trained model and a test tf.data.Dataset, then reports:
    - precision / recall / accuracy (macro, via tf.keras.metrics)
    - a confusion matrix plot (Fig.14 in the report)
    - a full sklearn classification_report (per-class precision/recall/F1)

Run with:
    python -m src.evaluate --model-path models/cnn_eye_disease_model.h5

Note: the original notebook mixed tf.data.Dataset APIs with
ImageDataGenerator-only attributes (test.class_indices, test.classes,
test_gen.classes), which don't exist on a tf.data.Dataset built via
image_dataset_from_directory. This version collects y_true / y_pred by
iterating the dataset directly, which works for either pipeline.
"""

import argparse
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from . import config
from .data_preprocessing import prepare_datasets


def plot_confusion_matrix(cm, classes, normalize=False, title="Confusion Matrix",
                           cmap=plt.cm.Blues, output_path=None):
    plt.figure(figsize=(10, 10))
    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized Confusion Matrix")
    else:
        print("Confusion Matrix, Without Normalization")
    print(cm)

    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, cm[i, j], horizontalalignment="center",
                  color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")

    if output_path:
        plt.savefig(output_path)
        print(f"Saved confusion matrix to {output_path}")
    plt.close()


def collect_predictions(model: tf.keras.Model, test_ds: tf.data.Dataset):
    """Iterate the test dataset once, returning (y_true, y_pred) numpy arrays."""
    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
    return np.array(y_true), np.array(y_pred)


def evaluate_model(model: tf.keras.Model, test_ds: tf.data.Dataset,
                    class_names=config.CLASS_NAMES, output_dir=config.OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)

    y_true, y_pred = collect_predictions(model, test_ds)

    precision = tf.keras.metrics.Precision()
    recall = tf.keras.metrics.Recall()
    accuracy = tf.keras.metrics.Accuracy()
    precision.update_state(y_true, y_pred)
    recall.update_state(y_true, y_pred)
    accuracy.update_state(y_true, y_pred)

    print("Precision:", precision.result().numpy())
    print("Recall:", recall.result().numpy())
    print("Accuracy:", accuracy.result().numpy())

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(
        cm, classes=class_names, title="Confusion Matrix",
        output_path=os.path.join(output_dir, "confusion_matrix.png"),
    )

    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)

    with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    return y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained eye-disease model.")
    parser.add_argument("--model-path", default=config.MODEL_PATH)
    parser.add_argument("--data-dir", default=config.DATA_DIR)
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model_path)
    _, _, test_ds = prepare_datasets(args.data_dir, clean=False)

    evaluate_model(model, test_ds)


if __name__ == "__main__":
    main()
