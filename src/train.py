"""
train.py
--------
End-to-end training script:
    1. configure GPU memory growth
    2. clean + load + split the dataset
    3. build the CNN
    4. train, saving TensorBoard logs
    5. plot loss / accuracy curves
    6. save the trained model to disk

Run with:
    python -m src.train
    python -m src.train --data-dir /path/to/dataset --epochs 40 --conv-blocks 4
"""

import argparse
import os

import matplotlib.pyplot as plt
import tensorflow as tf

from . import config
from .data_preprocessing import prepare_datasets
from .gpu_setup import configure_gpu
from .model import build_cnn_model


def plot_history(history: tf.keras.callbacks.History, output_dir: str = config.OUTPUT_DIR) -> None:
    """Save loss and accuracy curves as PNG files (matches Fig.10 / Fig.11 in the report)."""
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure()
    plt.plot(history.history["loss"], color="teal", label="loss")
    plt.plot(history.history["val_loss"], color="orange", label="val_loss")
    fig.suptitle("Loss", fontsize=20)
    plt.legend(loc="upper left")
    plt.savefig(os.path.join(output_dir, "loss_graph.png"))
    plt.close(fig)

    fig = plt.figure()
    plt.plot(history.history["accuracy"], color="teal", label="accuracy")
    plt.plot(history.history["val_accuracy"], color="orange", label="val_accuracy")
    fig.suptitle("Accuracy", fontsize=20)
    plt.legend(loc="upper left")
    plt.savefig(os.path.join(output_dir, "accuracy_graph.png"))
    plt.close(fig)

    print(f"Saved loss_graph.png and accuracy_graph.png to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the eye-disease CNN classifier.")
    parser.add_argument("--data-dir", default=config.DATA_DIR)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--conv-blocks", type=int, default=4,
                         help="Number of Conv2D+MaxPooling blocks (2-5).")
    parser.add_argument("--skip-clean", action="store_true",
                         help="Skip the invalid-image removal pass.")
    parser.add_argument("--model-out", default=config.MODEL_PATH)
    args = parser.parse_args()

    configure_gpu()

    train_ds, val_ds, test_ds = prepare_datasets(args.data_dir, clean=not args.skip_clean)

    model = build_cnn_model(num_conv_blocks=args.conv_blocks)
    model.summary()

    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=config.LOG_DIR)

    history = model.fit(
        train_ds,
        epochs=args.epochs,
        validation_data=val_ds,
        callbacks=[tensorboard_callback],
    )

    plot_history(history)

    test_loss, test_accuracy = model.evaluate(test_ds)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    model.save(args.model_out)
    print(f"Model saved to {args.model_out}")


if __name__ == "__main__":
    main()
