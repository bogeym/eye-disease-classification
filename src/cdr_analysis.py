"""
cdr_analysis.py
----------------
Classical (non deep-learning) image-processing helpers used to estimate the
Cup-to-Disc Ratio (CDR) of a fundus image, a structural biomarker used to
flag Glaucoma. This mirrors the exploratory CDR code from the original
notebook, cleaned up so each function has a single definition.

Note: extract_optic_disc_region / extract_cup_region use simple adaptive
thresholding / a fixed circular mask as a placeholder. They are meant as a
starting point for a proper optic-disc/cup segmentation model (e.g. the
U-Net described in the project report) rather than a clinically validated
technique.
"""

import cv2
import numpy as np


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Enhance contrast (histogram equalization) and denoise (Gaussian blur)."""
    image = cv2.equalizeHist(image)
    image = cv2.GaussianBlur(image, (5, 5), 0)
    return image


def extract_optic_disc_region(image: np.ndarray) -> np.ndarray:
    """Segment the optic disc via adaptive thresholding on the preprocessed image."""
    preprocessed = preprocess_image(image)
    optic_disc_region = cv2.adaptiveThreshold(
        preprocessed, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    return optic_disc_region


def extract_cup_region(image: np.ndarray) -> np.ndarray:
    """
    Approximate the optic cup as a circular region centered on the image,
    masked against the preprocessed image.
    """
    preprocessed = preprocess_image(image)

    cup_center = (image.shape[0] // 2, image.shape[1] // 2)
    cup_radius = min(image.shape[0], image.shape[1]) // 4

    cup_mask = np.zeros_like(image, dtype=np.uint8)
    cv2.circle(cup_mask, cup_center, cup_radius, 255, -1)

    cup_region = cv2.bitwise_and(preprocessed, cup_mask)
    return cup_region


def calculate_cdr(image_path: str) -> float:
    """
    Load a fundus image from disk and compute an approximate Cup-to-Disc
    Ratio: (cup area) / (optic disc area).
    """
    fundus_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if fundus_image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    preprocessed_image = preprocess_image(fundus_image)

    optic_disc_region = extract_optic_disc_region(preprocessed_image)
    cup_region = extract_cup_region(preprocessed_image)

    disc_area = cv2.countNonZero(optic_disc_region)
    cup_area = cv2.countNonZero(cup_region)

    if disc_area == 0:
        raise ValueError("Optic disc area computed as zero; cannot calculate CDR.")

    return cup_area / disc_area


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m src.cdr_analysis <path_to_fundus_image>")
        sys.exit(1)

    cdr = calculate_cdr(sys.argv[1])
    print(f"Cup-to-Disc Ratio (CDR): {cdr:.4f}")
