"""
gpu_setup.py
------------
Configures TensorFlow so it grows its GPU memory allocation on demand
instead of grabbing the whole device up front. This avoids the classic
"OOM" crash when multiple processes share a single GPU.

Usage:
    from src.gpu_setup import configure_gpu
    configure_gpu()
"""

import tensorflow as tf


def configure_gpu() -> None:
    """Enable memory growth on every visible GPU (no-op if there is no GPU)."""
    gpus = tf.config.experimental.list_physical_devices("GPU")
    if not gpus:
        print("No GPU found, running on CPU.")
        return

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            # Memory growth must be set before GPUs are initialized.
            print(f"Could not set memory growth for {gpu}: {exc}")

    print(f"Configured memory growth for {len(gpus)} GPU(s).")


if __name__ == "__main__":
    configure_gpu()
