"""License plate detection: custom YOLO weights with a CPU-only OpenCV fallback."""

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.preprocess import preprocess, to_grayscale

logger = logging.getLogger(__name__)

BBox = tuple[int, int, int, int]  # (x1, y1, x2, y2) pixels
Detection = tuple[BBox | None, float]  # (bbox, confidence in 0.0-1.0)

_MAX_WIDTH = 800  # working width for the OpenCV fallback
_MIN_ASPECT, _MAX_ASPECT = 1.1, 6.0  # covers two-line and one-line plates
_MIN_AREA_RATIO, _MAX_AREA_RATIO = 0.002, 0.95
_MIN_CHARS = 3  # fewer character-like blobs means "not a plate"


class PlateDetector:
    """Find the most likely license plate in an image."""

    def __init__(
        self, weights_path: str | Path | None = None, conf_threshold: float = 0.25
    ) -> None:
        """Load custom YOLO weights if given; otherwise use the OpenCV fallback."""
        self.conf_threshold = conf_threshold
        self._model = self._load_model(weights_path)

    @property
    def backend(self) -> str:
        """Name of the active backend: 'yolo' or 'opencv'."""
        return "yolo" if self._model is not None else "opencv"

    def detect(self, image: np.ndarray) -> Detection:
        """Return (bbox, conf) for the best plate, or (None, 0.0) if none is found."""
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")
        if self._model is not None:
            try:
                return self._detect_yolo(image)
            except Exception:  # any inference failure falls back to OpenCV
                logger.warning("YOLO inference failed; using OpenCV.", exc_info=True)
        return self._detect_opencv(image)

    @staticmethod
    def _load_model(weights_path: str | Path | None) -> Any:
        """Load a local YOLO model, or return None. Never downloads weights."""
        if weights_path is None:
            return None
        if not Path(weights_path).is_file():
            logger.warning("Weights not found: %s; using OpenCV.", weights_path)
            return None
        try:
            from ultralytics import YOLO

            return YOLO(str(weights_path))
        except Exception:  # missing package or corrupt weights
            logger.warning("Could not load YOLO; using OpenCV.", exc_info=True)
            return None

    def _detect_yolo(self, image: np.ndarray) -> Detection:
        """Run YOLO and keep the highest-confidence box."""
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        boxes = self._model.predict(image, conf=self.conf_threshold, verbose=False)[0].boxes
        if boxes is None or len(boxes) == 0:
            return None, 0.0
        best = int(boxes.conf.argmax())
        height, width = image.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in boxes.xyxy[best].tolist())
        bbox = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
        return bbox, float(boxes.conf[best])

    def _detect_opencv(self, image: np.ndarray) -> Detection:
        """Propose rectangular regions and score how plate-like each one is."""
        gray = to_grayscale(image)
        height, width = gray.shape
        scale = min(1.0, _MAX_WIDTH / width)
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        enhanced = preprocess(gray)
        edges = cv2.Canny(enhanced, 80, 200)

        best_box: BBox | None = None
        best_score = 0.0
        for box, fill in _propose_regions(enhanced, edges):
            score = _score_region(enhanced, edges, box, fill)
            if score > best_score:
                best_box, best_score = box, score

        if best_box is None or best_score < self.conf_threshold:
            return None, 0.0
        x1, y1, x2, y2 = (int(round(v / scale)) for v in best_box)
        return (x1, y1, min(width, x2), min(height, y2)), best_score


def _propose_regions(gray: np.ndarray, edges: np.ndarray) -> list[tuple[BBox, float]]:
    """Collect candidate boxes (with contour fill ratio) from three image cues."""
    # Cue 1: closed edges, i.e. the plate border.
    border = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # Cue 2: bright background (white and yellow plates).
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Cue 3: dense vertical strokes, i.e. the characters themselves.
    gradient = np.absolute(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gradient = cv2.normalize(gradient, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gradient = cv2.GaussianBlur(gradient, (5, 5), 0)
    _, strokes = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strokes = cv2.morphologyEx(
        strokes, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 7))
    )
    strokes = cv2.morphologyEx(strokes, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    image_area = gray.shape[0] * gray.shape[1]
    regions: list[tuple[BBox, float]] = []
    for mask in (border, bright, strokes):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 30 or h < 12:
                continue
            if not _MIN_ASPECT <= w / h <= _MAX_ASPECT:
                continue
            if not _MIN_AREA_RATIO <= (w * h) / image_area <= _MAX_AREA_RATIO:
                continue
            fill = cv2.contourArea(cv2.convexHull(contour)) / (w * h)
            regions.append(((x, y, x + w, y + h), min(1.0, fill)))
    return regions


def _score_region(gray: np.ndarray, edges: np.ndarray, box: BBox, fill: float) -> float:
    """Heuristic plate score in 0.0-1.0; 0.0 if too few characters are visible."""
    x1, y1, x2, y2 = box
    chars = _count_characters(gray[y1:y2, x1:x2])
    if chars < _MIN_CHARS:
        return 0.0
    # Plates usually hold 7-9 characters.
    char_score = max(0.0, 1.0 - max(0, 7 - chars, chars - 9) / 5)
    edge_density = np.count_nonzero(edges[y1:y2, x1:x2]) / ((x2 - x1) * (y2 - y1))
    edge_score = min(1.0, edge_density / 0.15)
    return float(0.6 * char_score + 0.2 * fill + 0.2 * edge_score)


def _count_characters(roi: np.ndarray) -> int:
    """Count character-sized blobs, trying dark-on-light and light-on-dark."""
    roi = cv2.resize(roi, (240, max(1, round(roi.shape[0] * 240 / roi.shape[1]))))
    roi_h, roi_w = roi.shape
    best = 0
    for mode in (cv2.THRESH_BINARY_INV, cv2.THRESH_BINARY):
        _, mask = cv2.threshold(roi, 0, 255, mode + cv2.THRESH_OTSU)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        count = 0
        for x, y, w, h, area in stats[1:]:  # label 0 is the background
            touches_border = x == 0 or y == 0 or x + w >= roi_w or y + h >= roi_h
            if (
                not touches_border
                and 0.25 * roi_h <= h <= 0.9 * roi_h
                and 0.01 * roi_w <= w <= 0.2 * roi_w
                and h >= w
                and area >= 0.15 * w * h
            ):
                count += 1
        best = max(best, count)
    return best
