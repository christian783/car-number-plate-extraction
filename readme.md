# Car Number Plate Extraction System
**Y3 Practical Assignment — ANPR Pipeline**

A complete Automatic Number Plate Recognition (ANPR) system built with Python, OpenCV, and Tesseract OCR. The system detects, aligns, reads, validates, and logs vehicle number plates from a live camera feed — running entirely on CPU without any deep learning dependencies.

---

## Pipeline Overview

```
Camera Frame
    │
    ▼
Plate Detection      ← contour analysis + aspect-ratio filtering
    │
    ▼
Plate Alignment      ← perspective warp → 450×140 px canonical image
    │
    ▼
OCR Preprocessing    ← grayscale → Gaussian blur → Otsu threshold
    │
    ▼
Tesseract OCR        ← extracts alphanumeric characters
    │
    ▼
Regex Validation     ← checks pattern: 3 letters + 3 digits + 1 letter
    │
    ▼
Temporal Confirmation ← majority vote over last 5 frames
    │
    ▼
CSV Log              ← saves confirmed plate + timestamp to data/plates.csv
```

---

## Project Structure

```
anpr-project/
├── README.md
├── requirements.txt
│
├── src/
│   ├── detect.py      # Stage 1 — plate detection only
│   ├── align.py       # Stage 2 — detection + perspective correction
│   ├── ocr.py         # Stage 3 — detection + alignment + OCR
│   ├── validate.py    # Stage 4 — detection + alignment + OCR + regex validation
│   └── main.py        # Full pipeline — all stages + CSV logging
│
├── data/
│   └── plates.csv     # Output log (created automatically)
│
└── screenshots/
    ├── detection.png
    ├── alignment.png
    └── ocr.png
```

Each `src/` file is a self-contained, independently runnable stage — allowing you to test and understand each step before running the full pipeline.

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/anpr-project.git
cd anpr-project
```

### 2. Create a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. Install Tesseract OCR engine

**Ubuntu / Debian (WSL included):**
```bash
sudo apt update && sudo apt install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

**Windows:**
Download from: https://github.com/UB-Mannheim/tesseract/wiki  
After installing, add Tesseract to your system PATH.

**Verify installation:**
```bash
tesseract --version
```

---

## Running the System

Run each stage independently to validate each step:

```bash
# Stage 1 — Detection only
python src/detect.py

# Stage 2 — Detection + alignment
python src/align.py

# Stage 3 — Detection + alignment + OCR
python src/ocr.py

# Stage 4 — Detection + alignment + OCR + regex validation
python src/validate.py

# Full pipeline — all stages + CSV logging
python src/main.py
```

Press **q** to quit any stage.

---

## How Each Stage Works

### Stage 1 — Detection (`detect.py`)
Converts the frame to grayscale, applies Gaussian blur and Canny edge detection, then finds contours. Each contour is filtered by minimum area (`600 px²`) and aspect ratio (`2.0 – 8.0`). Matching contours are highlighted with green bounding boxes.

### Stage 2 — Alignment (`align.py`)
Takes the largest detected candidate and extracts its four corner points. These are ordered (top-left → top-right → bottom-right → bottom-left) and used to compute a perspective transform matrix. The plate region is warped into a clean `450 × 140 px` rectangle.

### Stage 3 — OCR (`ocr.py`)
The aligned plate is converted to grayscale, blurred, and thresholded using Otsu's method to produce a high-contrast binary image. Tesseract runs in single-word mode (`--psm 8`) with a whitelist of alphanumeric characters only.

### Stage 4 — Validation (`validate.py`)
The raw OCR string is searched for the Rwandan plate pattern using a regular expression: `[A-Z]{3}[0-9]{3}[A-Z]`. Only matching results are shown as `VALID`. Unmatched results appear in orange for debugging.

### Full Pipeline — Temporal Confirmation + CSV (`main.py`)
Valid plates are collected into a rolling buffer of 5 frames. A majority vote confirms the most frequently seen plate. The confirmed plate is saved to `data/plates.csv` with a timestamp, with a 10-second cooldown per vehicle to suppress duplicate entries.

---

## Output

Confirmed plates are logged to `data/plates.csv`:

```
Plate Number,Timestamp
RAH972U,2026-03-12 14:05:23
RAB451K,2026-03-12 14:07:11
```

---

## Screenshots

| Stage | Preview |
|-------|---------|
| Detection | ![detection](screenshots/detection.png) |
| Alignment | ![alignment](screenshots/alignment.png) |
| OCR Result | ![ocr](screenshots/ocr.png) |

---

## Notes & Limitations

- The contour-based detector works best when the plate is roughly facing the camera (limited tilt or perspective).
- OCR may confuse similar characters such as `B/8`, `O/0`, and `S/5` — the regex validation catches most of these cases.
- Tested on Rwandan plate format: `XXX000X` (3 letters + 3 digits + 1 letter).
- Designed for CPU-only execution — no GPU required.

---

## References

1. Baziramwabo, G. (2025). *Car Number Plate Extraction in Three Steps*. Benax Technologies Ltd / Rwanda Coding Academy.
2. OpenCV Documentation — https://docs.opencv.org
3. Tesseract OCR — https://github.com/tesseract-ocr/tesseract
4. Smith, R. (2007). An Overview of the Tesseract OCR Engine. *Proceedings of ICDAR*.
5. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.