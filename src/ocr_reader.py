"""Plate text recognition: crop the plate, run EasyOCR, normalize the result."""

import logging
import re
from typing import Any

import cv2
import numpy as np

from src.preprocess import to_grayscale

logger = logging.getLogger(__name__)

BBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) pixels
OcrItem = tuple[list[list[float]], str, float]  # (corner points, text, confidence)

_NON_PLATE_CHARS = re.compile(r"[^A-Z0-9]+")
_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-."
_MIN_CROP_HEIGHT = 96  # smaller crops are upscaled before OCR
# Province (2 digits), series (a letter, then optionally a letter or digit), 4-5 digits.
_VN_PLATE = re.compile(r"\d{2}[A-Z][A-Z0-9]?\d{4,5}")


def normalize_plate_text(raw: str) -> str:
    """Uppercase the text and keep only A-Z and 0-9."""
    return _NON_PLATE_CHARS.sub("", raw.upper())


def fix_vn_one(text: str) -> str:
    """Read 'I' as '1' where a Vietnamese plate allows a digit.

    Vietnamese plates do not use the letter I. The text is returned unchanged
    if the corrected string still does not look like a plate. The third
    character must be a letter, so it is never replaced.
    """
    fixed = "".join(c if i == 2 or c != "I" else "1" for i, c in enumerate(text))
    return fixed if _VN_PLATE.fullmatch(fixed) else text


def is_vn_plate_format(text: str) -> bool:
    """True if text has the shape of a Vietnamese plate (not proof it is correct)."""
    return _VN_PLATE.fullmatch(text) is not None


def crop_plate(image: np.ndarray, bbox: BBox, padding: float = 0.05) -> np.ndarray | None:
    """Crop bbox with a relative margin; return None if nothing is inside the image."""
    if image is None or image.size == 0:
        return None
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    pad_x = int(round((x2 - x1) * padding))
    pad_y = int(round((y2 - y1) * padding))
    left, top = max(0, x1 - pad_x), max(0, y1 - pad_y)
    right, bottom = min(width, x2 + pad_x), min(height, y2 + pad_y)
    if right <= left or bottom <= top:
        return None
    return image[top:bottom, left:right].copy()


class PlateReader:
    """Read plate text with EasyOCR, returning an empty string when it cannot."""

    def __init__(self, gpu: bool = False, min_confidence: float = 0.1) -> None:
        """Configure the reader; EasyOCR itself is loaded on first use."""
        self.gpu = gpu
        self.min_confidence = min_confidence
        self._reader: Any = None
        self._load_failed = False

    @property
    def available(self) -> bool:
        """True if EasyOCR is usable. Loads it on the first call."""
        return self._get_reader() is not None

    def read(self, image: np.ndarray, bbox: BBox | None) -> str:
        """Return the normalized plate text inside bbox, or '' if unreadable."""
        if bbox is None:
            return ""
        reader = self._get_reader()
        if reader is None:
            return ""
        try:
            crop = crop_plate(image, bbox)
            if crop is None:
                return ""
            items = reader.readtext(_prepare_crop(crop), allowlist=_ALLOWLIST)
            kept = [item for item in items if item[2] >= self.min_confidence]
            raw = "".join(item[1] for item in _reading_order(kept))
            return fix_vn_one(normalize_plate_text(raw))
        except Exception:  # OCR must never stop the pipeline
            logger.warning("OCR failed; returning empty text.", exc_info=True)
            return ""

    def _get_reader(self) -> Any:
        """Create the EasyOCR reader once; remember failure to avoid retrying."""
        if self._reader is None and not self._load_failed:
            try:
                import easyocr

                # The first run downloads the model weights.
                self._reader = easyocr.Reader(["en"], gpu=self.gpu, verbose=False)
            except Exception:  # missing package, failed download, broken torch
                logger.warning("EasyOCR unavailable; text will be empty.", exc_info=True)
                self._load_failed = True
        return self._reader


def _prepare_crop(crop: np.ndarray) -> np.ndarray:
    """Convert to grayscale and upscale small plates."""
    gray = to_grayscale(crop)
    height = gray.shape[0]
    if height < _MIN_CROP_HEIGHT:
        scale = _MIN_CROP_HEIGHT / height
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return gray


def _reading_order(items: list[OcrItem]) -> list[OcrItem]:
    """Sort OCR boxes top line first, then left to right (two-line plates)."""
    lines: list[list[OcrItem]] = []
    for item in sorted(items, key=_center_y):
        if lines:
            previous = lines[-1][0]
            heights = [max(p[1] for p in b[0]) - min(p[1] for p in b[0]) for b in (previous, item)]
            if _center_y(item) - _center_y(previous) < 0.5 * min(heights):
                lines[-1].append(item)
                continue
        lines.append([item])
    return [
        item
        for line in lines
        for item in sorted(line, key=lambda entry: min(p[0] for p in entry[0]))
    ]


def _center_y(item: OcrItem) -> float:
    """Vertical center of an OCR box."""
    return sum(point[1] for point in item[0]) / len(item[0])
