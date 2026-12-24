# Task 2: License Plate Recognition from Images (IT159 AI)

## Core Requirements (Aligned with Rubric P4: 5 Functions)
1. Upload & preprocess preview: grayscale conversion, denoising, and contrast enhancement.
2. Plate detection: bounding box coordinates + confidence score (with a lightweight CPU-safe fallback if no custom YOLO weights exist).
3. OCR recognition: crop plate region from bounding box, run EasyOCR with error guard/fallback, and clean/normalize plate text with regex.
4. Batch/sample inference & export: run on images inside `sample_images/` and export results to CSV.
5. Session history & metrics: track processed results in session history, displaying latency (ms) and confidence/accuracy summary.

## Data Contract
- `src/types.py`: Define `PlateResult` dataclass with fields: `image_name`, `bbox`, `conf`, `text`, `latency_ms`, `preprocessed_ok`.

## Target Directory Layout
- `requirements.txt` (streamlit, ultralytics, easyocr, opencv-python, pandas)
- `src/types.py`
- `src/preprocess.py`
- `src/detector.py`
- `src/ocr_reader.py`
- `src/exporter.py`
- `app.py`