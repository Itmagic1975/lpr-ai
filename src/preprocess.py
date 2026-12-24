"""Image preprocessing: grayscale conversion, denoising, contrast enhancement."""

import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR, BGRA or single-channel uint8 image to grayscale."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 image, got {image.dtype}.")
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            return image[:, :, 0].copy()
        if channels == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}.")


def denoise(gray: np.ndarray) -> np.ndarray:
    """Reduce noise while keeping character edges sharp (bilateral filter)."""
    return cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)


def enhance_contrast(gray: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Boost local contrast with CLAHE."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe.apply(gray)


def preprocess(image: np.ndarray) -> np.ndarray:
    """Run grayscale, denoising and contrast enhancement in order."""
    return enhance_contrast(denoise(to_grayscale(image)))
