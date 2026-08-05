"""
preprocess.py — Clean up a real photo before we try to read it.

Goal: turn a messy phone photo of handwriting into a tidy **binary** image where
the ink is WHITE and the background is BLACK — the same convention EMNIST uses.

Pipeline: grayscale -> denoise -> adaptive threshold (invert) -> deskew.

Everything here is classic OpenCV; no deep learning.
"""

from __future__ import annotations

import cv2
import numpy as np


def load_image(path: str) -> np.ndarray:
    """Read an image from disk as a BGR array (raises if the path is bad)."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def denoise(gray: np.ndarray) -> np.ndarray:
    """Remove speckle noise while keeping edges reasonably sharp."""
    return cv2.fastNlMeansDenoising(gray, h=10)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Adaptive threshold -> white ink on black background (uint8 0/255).

    We use THRESH_BINARY_INV because paper is bright and ink is dark, but we
    want the *ink* to be the bright (foreground) pixels, matching EMNIST.
    """
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31, C=10,
    )
    # A light morphological open removes tiny stray dots.
    kernel = np.ones((2, 2), np.uint8)
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)


def deskew(binary: np.ndarray) -> np.ndarray:
    """Straighten a slightly rotated page using image moments.

    If the writing is tilted, the second-order moments tell us the shear; we
    undo it with an affine warp. Skips the correction if the image is nearly
    straight or has too little ink.
    """
    m = cv2.moments(binary)
    if abs(m["mu02"]) < 1e-2:
        return binary
    skew = m["mu11"] / m["mu02"]
    if abs(skew) < 0.01:
        return binary
    h, w = binary.shape
    M = np.float32([[1, skew, -0.5 * h * skew], [0, 1, 0]])
    return cv2.warpAffine(
        binary, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0
    )


def preprocess_image(path_or_array) -> np.ndarray:
    """Full cleanup. Accepts a file path OR an already-loaded BGR/gray array.

    Returns a binary (0/255) image: white ink on black background.
    """
    img = load_image(path_or_array) if isinstance(path_or_array, str) else path_or_array
    gray = to_grayscale(img)
    gray = denoise(gray)
    binary = binarize(gray)
    binary = deskew(binary)
    return binary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="results/preprocessed.png")
    args = ap.parse_args()

    result = preprocess_image(args.image)
    cv2.imwrite(args.out, result)
    print(f"Saved cleaned image -> {args.out}")
