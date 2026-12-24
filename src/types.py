"""Shared data contract for the license plate recognition pipeline."""

from dataclasses import dataclass


@dataclass
class PlateResult:
    """Recognition result for one license plate in one image."""

    image_name: str
    bbox: tuple[int, int, int, int] | None  # (x1, y1, x2, y2) pixels; None if no plate
    conf: float  # detection confidence, 0.0 to 1.0
    text: str  # normalized plate text; empty if unreadable
    latency_ms: float
    preprocessed_ok: bool
