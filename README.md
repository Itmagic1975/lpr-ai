# Vietnamese License Plate Recognition

A Streamlit web app that detects and reads Vietnamese license plates, built for course **IT159**.

**Author:** Nguyễn Đăng Trường (MAMAIU25039)

## Overview

The application (`app.py`) is a 5-tab Streamlit interface, with all modules sharing a single `PlateResult` schema (`src/types.py`).

Plate detection uses YOLO weights if available. Otherwise, it automatically falls back to an OpenCV heuristic detector designed for CPU-only laptops, which ranks candidate regions as follows:

```
score = 0.6 * characters + 0.2 * shape fill + 0.2 * edge density
```

## Features

| Tab | Description |
|-----|-------------|
| **1. Preprocess** | Grayscale conversion, bilateral filtering, and CLAHE |
| **2. Detection** | Threshold slider (default `0.25`), backend label, and a transparency note about the heuristic detector |
| **3. OCR** | EasyOCR with two-line plate sorting and `fix_vn_one` cleanup |
| **4. Batch & Export** | Batch processing with CSV export via `src/exporter.py` |
| **5. History** | Review of past recognition results |

## Project Structure

```
lpr-ai/
├── app.py              # Streamlit application
├── requirements.txt    # Python dependencies
├── src/                # Core modules (types, detection, OCR, export)
└── sample_images/      # Test images
```

## Quick Start

Requires Python 3.10+.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Evaluation

Results on 10 sample images:

| Metric | Result |
|--------|--------|
| Plate detection | 9/10 (90%) |
| Text recognition | 9/10 (90%) |
| Exact match | 5/10 (50%) |
| Latency | ~1 s per image |

## Limitations and Future Work

**Current limitations**

- `fix_vn_one` only handles `I`/`1` confusion, not others such as `V`/`M`.
- Only the single best plate is returned for each image.
- The evaluation set is small (10 images), so results are indicative only.

**Future work**

- Extend OCR post-processing to cover more character confusions.
- Support multiple plates per image.
- Evaluate on a larger and more diverse dataset.
