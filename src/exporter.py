"""Export recognition results to CSV and summarize session metrics."""

import csv
import io
from pathlib import Path

from src.types import PlateResult

CSV_COLUMNS = (
    "image_name",
    "x1",
    "y1",
    "x2",
    "y2",
    "conf",
    "text",
    "latency_ms",
    "preprocessed_ok",
)
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def result_to_row(result: PlateResult) -> dict[str, object]:
    """Flatten one result into a row; bbox columns are blank if no plate."""
    x1, y1, x2, y2 = result.bbox if result.bbox is not None else ("", "", "", "")
    name = result.image_name
    if name.startswith(_FORMULA_PREFIXES):  # stop spreadsheets running it as a formula
        name = f"'{name}"
    return {
        "image_name": name,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "conf": round(result.conf, 4),
        "text": result.text,
        "latency_ms": round(result.latency_ms, 1),
        "preprocessed_ok": result.preprocessed_ok,
    }


def to_csv_string(results: list[PlateResult]) -> str:
    """Render results as CSV text with a header row."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(result_to_row(result) for result in results)
    return buffer.getvalue()


def export_csv(results: list[PlateResult], path: str | Path) -> Path:
    """Write results to a CSV file, creating parent folders, and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig lets Excel display non-ASCII file names correctly.
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        handle.write(to_csv_string(results))
    return path


def summarize(results: list[PlateResult]) -> dict[str, float]:
    """Compute counts, rates, mean confidence and latency.

    Rates measure how often something was found or read, not whether it is
    correct: accuracy would need ground-truth labels.
    """
    total = len(results)
    detected = [result for result in results if result.bbox is not None]
    recognized = sum(1 for result in results if result.text)
    total_latency = sum(result.latency_ms for result in results)
    return {
        "total": total,
        "detected": len(detected),
        "recognized": recognized,
        "detection_rate": len(detected) / total if total else 0.0,
        "recognition_rate": recognized / total if total else 0.0,
        "avg_conf": sum(r.conf for r in detected) / len(detected) if detected else 0.0,
        "avg_latency_ms": total_latency / total if total else 0.0,
        "total_latency_ms": total_latency,
    }
