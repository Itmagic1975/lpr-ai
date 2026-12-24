"""Streamlit UI for the license plate recognition pipeline."""

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.detector import PlateDetector
from src.exporter import result_to_row, summarize, to_csv_string
from src.ocr_reader import PlateReader, crop_plate, is_vn_plate_format
from src.preprocess import denoise, enhance_contrast, to_grayscale
from src.types import PlateResult

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "sample_images"
WEIGHTS_PATH = ROOT / "models" / "best.pt"  # optional custom YOLO weights
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Analysis:
    """A result plus the intermediate images shown in the UI."""

    result: PlateResult
    image: np.ndarray
    stages: dict[str, np.ndarray] = field(default_factory=dict)


@st.cache_resource(max_entries=4)
def load_detector(conf_threshold: float) -> PlateDetector:
    """Create one detector per confidence threshold."""
    weights = WEIGHTS_PATH if WEIGHTS_PATH.is_file() else None
    return PlateDetector(weights_path=weights, conf_threshold=conf_threshold)


@st.cache_resource
def load_reader() -> PlateReader:
    """Create the shared CPU OCR reader."""
    return PlateReader(gpu=False)


def decode_image(data: bytes) -> np.ndarray | None:
    """Decode image bytes to BGR, or return None if they are not a valid image."""
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def analyze(
    name: str, image: np.ndarray, detector: PlateDetector, reader: PlateReader
) -> Analysis:
    """Run preprocessing, detection and OCR on one image and time them."""
    reader.available  # load EasyOCR first so model loading is not counted as latency
    start = time.perf_counter()
    stages: dict[str, np.ndarray] = {}
    try:
        stages["Grayscale"] = to_grayscale(image)
        stages["Denoised"] = denoise(stages["Grayscale"])
        stages["Contrast enhanced"] = enhance_contrast(stages["Denoised"])
        preprocessed_ok = True
    except (ValueError, cv2.error):
        preprocessed_ok = False
    bbox, conf = detector.detect(image)
    text = reader.read(image, bbox)
    latency_ms = (time.perf_counter() - start) * 1000
    result = PlateResult(name, bbox, conf, text, latency_ms, preprocessed_ok)
    return Analysis(result, image, stages)


def score_label(backend: str) -> str:
    """Name the detection score according to what the backend really produces."""
    return "Heuristic score" if backend == "opencv" else "Detection confidence"


def draw_detection(image: np.ndarray, result: PlateResult) -> np.ndarray:
    """Return a copy of the image with the bbox and detection score drawn on it."""
    canvas = image.copy()
    if result.bbox is None:
        return canvas
    x1, y1, x2, y2 = result.bbox
    thickness = max(2, round(max(canvas.shape[:2]) / 400))
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), thickness)
    scale = max(0.6, thickness / 3)
    origin = (x1, max(y1 - 8, round(30 * scale)))
    cv2.putText(
        canvas, f"score {result.conf:.2f}", origin,
        cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 0), thickness,
    )
    return canvas


def results_table(results: list[PlateResult]) -> pd.DataFrame:
    """Build a display table with the same columns as the CSV export."""
    frame = pd.DataFrame([result_to_row(result) for result in results])
    for column in ("x1", "y1", "x2", "y2"):  # blank cells would break Arrow typing
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    return frame


def show_table(results: list[PlateResult], backend: str) -> None:
    """Show the results table with clearer headers; CSV column names are unchanged."""
    st.dataframe(
        results_table(results),
        hide_index=True,
        width="stretch",
        column_config={
            "conf": st.column_config.NumberColumn(score_label(backend)),
            "text": st.column_config.TextColumn("OCR text (unverified)"),
        },
    )


def show_metrics(results: list[PlateResult], backend: str) -> None:
    """Show summary counts, rates, detection score and latency."""
    stats = summarize(results)
    total = int(stats["total"])
    top = st.columns(3)
    top[0].metric("Images", total)
    top[1].metric(
        "Images with a box",
        f"{stats['detection_rate']:.0%}",
        help=f"{stats['detected']} of {total}. A box may be in the wrong place.",
    )
    top[2].metric(
        "Images with any text",
        f"{stats['recognition_rate']:.0%}",
        help=f"{stats['recognized']} of {total}. Non-empty text may be partial or wrong.",
    )
    bottom = st.columns(3)
    bottom[0].metric(f"Avg {score_label(backend).lower()}", f"{stats['avg_conf']:.2f}")
    bottom[1].metric("Avg latency", f"{stats['avg_latency_ms']:.0f} ms")
    bottom[2].metric("Total latency", f"{stats['total_latency_ms']:.0f} ms")
    st.caption(
        "These are not accuracy figures. Exact-match accuracy (every character correct) "
        "needs ground-truth labels, which this app does not have."
    )


def csv_download(label: str, results: list[PlateResult], file_name: str) -> None:
    """Offer results as a CSV file that Excel opens correctly."""
    st.download_button(
        label,
        data=to_csv_string(results).encode("utf-8-sig"),
        file_name=file_name,
        mime="text/csv",
    )


def process_upload(
    detector: PlateDetector, reader: PlateReader, conf_threshold: float
) -> Analysis | None:
    """Analyze the uploaded file once per (file, threshold) and record it."""
    upload = st.file_uploader(
        "Upload a vehicle image", type=[s.lstrip(".") for s in sorted(IMAGE_SUFFIXES)]
    )
    if upload is None:
        st.info("Upload an image to start.")
        return None
    data = upload.getvalue()
    key = (upload.name, hashlib.sha256(data).hexdigest(), conf_threshold)
    if st.session_state.get("upload_key") != key:
        image = decode_image(data)
        if image is None:
            st.error("This file could not be read as an image.")
            return None
        try:
            with st.spinner("Running recognition (the first run loads the OCR model)..."):
                analysis = analyze(upload.name, image, detector, reader)
        except Exception as error:  # keep the UI alive on unexpected failures
            st.error(f"Recognition failed: {error}")
            return None
        st.session_state.upload_key = key
        st.session_state.upload_analysis = analysis
        st.session_state.history.append(analysis.result)
    return st.session_state.upload_analysis


def show_preprocessing(analysis: Analysis) -> None:
    """Show the original image next to each preprocessing stage."""
    if not analysis.result.preprocessed_ok:
        st.warning("Preprocessing failed for this image.")
    columns = st.columns(2)
    columns[0].image(analysis.image, caption="Original", channels="BGR", width="stretch")
    for index, (title, stage) in enumerate(analysis.stages.items(), start=1):
        columns[index % 2].image(stage, caption=title, width="stretch")


def show_detection(analysis: Analysis, backend: str) -> None:
    """Show the detected bounding box, its coordinates and detection score."""
    result = analysis.result
    st.image(draw_detection(analysis.image, result), channels="BGR", width="stretch")
    if result.bbox is None:
        st.warning("No license plate detected. Try a lower detection threshold.")
        return
    x1, y1, x2, y2 = result.bbox
    columns = st.columns(2)
    columns[0].metric(score_label(backend), f"{result.conf:.2f}")
    columns[1].metric("Size (px)", f"{x2 - x1} x {y2 - y1}")
    st.code(f"x1={x1}, y1={y1}, x2={x2}, y2={y2}", language=None)


def show_ocr(analysis: Analysis, reader: PlateReader) -> None:
    """Show the cropped plate and the normalized text."""
    result = analysis.result
    if not reader.available:
        st.warning("EasyOCR is unavailable, so no text can be read. Check the terminal log.")
    crop = None if result.bbox is None else crop_plate(analysis.image, result.bbox)
    if crop is None:
        st.info("No plate region to read.")
        return
    st.image(crop, caption="Plate crop", channels="BGR")
    if result.text:
        st.subheader("Normalized text")
        st.code(result.text, language=None)
        if not is_vn_plate_format(result.text):
            st.warning(
                "This does not match the usual Vietnamese plate pattern. "
                "It may be partial or misread."
            )
        st.caption(
            "Unverified OCR output: check it against the image. Separators are removed, "
            "and the detection score does not rate the text."
        )
    else:
        st.warning("The plate text could not be read.")
    st.caption(f"Total pipeline latency: {result.latency_ms:.0f} ms")


def run_batch(detector: PlateDetector, reader: PlateReader) -> None:
    """Run inference on every image in sample_images/ and offer the CSV."""
    paths = sorted(
        p for p in SAMPLE_DIR.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    st.write(f"{len(paths)} image(s) found in `{SAMPLE_DIR.name}/`.")
    if st.button("Run batch", type="primary", disabled=not paths):
        results: list[PlateResult] = []
        failed: list[str] = []
        progress = st.progress(0.0, text="Starting...")
        for index, path in enumerate(paths, start=1):
            progress.progress((index - 1) / len(paths), text=f"Processing {path.name}")
            try:
                image = decode_image(path.read_bytes())
                if image is None:
                    raise ValueError("not a readable image")
                results.append(analyze(path.name, image, detector, reader).result)
            except Exception as error:  # one bad file must not stop the batch
                failed.append(f"{path.name}: {error}")
                results.append(PlateResult(path.name, None, 0.0, "", 0.0, False))
        progress.progress(1.0, text="Done")
        st.session_state.batch_results = results
        st.session_state.batch_failed = failed
        st.session_state.history.extend(results)

    results = st.session_state.get("batch_results")
    if not results:
        return
    if not reader.available:
        st.warning("EasyOCR is unavailable, so the text column is empty.")
    for message in st.session_state.batch_failed:
        st.error(message)
    show_metrics(results, detector.backend)
    show_table(results, detector.backend)
    csv_download("Download batch CSV", results, "batch_results.csv")


def clear_history() -> None:
    """Forget all recorded results."""
    st.session_state.history = []


def show_history(backend: str) -> None:
    """Show every result of this session with latency and summary metrics."""
    history: list[PlateResult] = st.session_state.history
    if not history:
        st.info("No results yet. Upload an image or run the batch.")
        return
    show_metrics(history, backend)
    show_table(history, backend)
    st.subheader("Latency per run (ms)")
    st.line_chart(pd.DataFrame({"latency_ms": [r.latency_ms for r in history]}))
    csv_download("Download history CSV", history, "session_history.csv")
    st.button("Clear history", on_click=clear_history)


def main() -> None:
    """Lay out the page: one tab per required function."""
    st.set_page_config(page_title="License Plate Recognition", layout="wide")
    st.title("License Plate Recognition")
    st.session_state.setdefault("history", [])

    conf_threshold = st.sidebar.slider("Detection threshold", 0.05, 0.95, 0.25, 0.05)
    detector = load_detector(conf_threshold)
    reader = load_reader()
    st.sidebar.write(f"Detector backend: **{detector.backend}**")
    if detector.backend == "opencv":
        st.sidebar.caption(
            "No YOLO weights in use: the detection score is an OpenCV heuristic, "
            "not a model probability."
        )

    tabs = st.tabs(
        ["1. Preprocess", "2. Detection", "3. OCR", "4. Batch & export", "5. History"]
    )
    with tabs[0]:
        analysis = process_upload(detector, reader, conf_threshold)
        if analysis:
            show_preprocessing(analysis)
    renderers = (
        (tabs[1], lambda a: show_detection(a, detector.backend)),
        (tabs[2], lambda a: show_ocr(a, reader)),
    )
    for tab, render in renderers:
        with tab:
            if analysis:
                render(analysis)
            else:
                st.info("Upload an image in tab 1 first.")
    with tabs[3]:
        run_batch(detector, reader)
    with tabs[4]:
        show_history(detector.backend)


if __name__ == "__main__":
    main()
