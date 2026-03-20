"""
main.py — Full Live ANPR Pipeline
Integrates all stages: Detection → Alignment → OCR → Validation
→ Temporal Confirmation → CSV Logging

Pipeline flow:
  Camera Frame
    └─> Plate Detection (contour + geometry)
          └─> Plate Alignment (perspective warp)
                └─> OCR Preprocessing (grayscale → blur → threshold)
                      └─> Tesseract OCR
                            └─> Regex Validation
                                  └─> Temporal Confirmation (majority vote)
                                        └─> CSV Log (plates.csv)

Run: python src/main.py
Press q to quit.
"""

import cv2
import numpy as np
import pytesseract
import re
import csv
import os
import time
from collections import Counter

import utils.transport
import utils.session
# ─── Constants ────────────────────────────────────────────────────────────────

MIN_AREA       = 600
AR_MIN, AR_MAX = 2.0, 8.0
W_OUT, H_OUT   = 450, 140

PLATE_RE    = re.compile(r'[A-Z]{3}[0-9]{3}[A-Z]')   # Rwanda plate format
BUFFER_SIZE = 5          # frames to collect before majority vote
COOLDOWN    = 10         # seconds before the same plate is saved again

TESS_CONFIG = (
    "--psm 8 --oem 3 "
    "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "plates.csv")


# ─── CSV initialisation ────────────────────────────────────────────────────────

def init_csv(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(["Plate Number", "Timestamp"])
        print(f"[CSV] Created log file: {path}")


# ─── Detection ────────────────────────────────────────────────────────────────

def find_plate_candidates(frame):
    gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur      = cv2.GaussianBlur(gray, (5, 5), 0)
    edges     = cv2.Canny(blur, 100, 200)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA:
            continue
        rect = cv2.minAreaRect(cnt)
        (_, _), (w, h), _ = rect
        if w <= 0 or h <= 0:
            continue
        ar = max(w, h) / max(1.0, min(w, h))
        if AR_MIN <= ar <= AR_MAX:
            candidates.append(rect)
    return candidates


# ─── Alignment ────────────────────────────────────────────────────────────────

def order_points(pts):
    pts          = np.array(pts, dtype=np.float32)
    s            = pts.sum(axis=1)
    diff         = np.diff(pts, axis=1)
    top_left     = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right    = pts[np.argmin(diff)]
    bottom_left  = pts[np.argmax(diff)]
    return np.array(
        [top_left, top_right, bottom_right, bottom_left],
        dtype=np.float32
    )


def warp_plate(frame, rect):
    box = cv2.boxPoints(rect)
    src = order_points(box)
    dst = np.array([
        [0, 0], [W_OUT - 1, 0],
        [W_OUT - 1, H_OUT - 1], [0, H_OUT - 1],
    ], dtype=np.float32)
    M      = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(frame, M, (W_OUT, H_OUT))
    return warped


# ─── OCR ──────────────────────────────────────────────────────────────────────

def read_plate_text(plate_img):
    gray   = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]
    text = pytesseract.image_to_string(thresh, config=TESS_CONFIG)
    return text.upper().replace(" ", "").replace("-", "")


# ─── Validation ───────────────────────────────────────────────────────────────

def extract_valid_plate(text):
    m = PLATE_RE.search(text)
    return m.group(0) if m else None


# ─── Temporal confirmation ────────────────────────────────────────────────────

def majority_vote(buffer):
    if not buffer:
        return None
    return Counter(buffer).most_common(1)[0][0]


# ─── CSV logging ──────────────────────────────────────────────────────────────

def save_plate(path, plate, timestamp):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([plate, timestamp])
    print(f"[SAVED] {plate}  at {timestamp}")


# ─── Main loop ────────────────────────────────────────────────────────────────

def main():
    init_csv(CSV_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera not opened. Check device permissions or index.")

    print("Full ANPR Pipeline running — press q to quit\n")

    plate_buffer    = []
    last_saved_plate = None
    last_saved_time  = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        vis        = frame.copy()
        candidates = find_plate_candidates(frame)

        if candidates:
            # pick largest candidate by bounding-box area
            rect     = max(candidates, key=lambda r: r[1][0] * r[1][1])
            box      = cv2.boxPoints(rect).astype(int)
            cv2.polylines(vis, [box], True, (0, 255, 0), 2)

            # ── Alignment ──
            plate_img = warp_plate(frame, rect)

            # ── OCR ──
            raw_text    = read_plate_text(plate_img)
            valid_plate = extract_valid_plate(raw_text)

            if valid_plate:
                # ── Temporal confirmation ──
                plate_buffer.append(valid_plate)
                if len(plate_buffer) > BUFFER_SIZE:
                    plate_buffer.pop(0)

                confirmed = majority_vote(plate_buffer)

                # Annotate on frame
                x = min(int(np.max(box[:, 0])) - 300, vis.shape[1] - 250)
                y = min(int(np.max(box[:, 1])) + 25,  vis.shape[0] - 10)
                cv2.putText(vis, f"CONFIRMED: {confirmed}", (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                # ── CSV logging (with duplicate suppression) ──
                now = time.time()
                if (
                    confirmed
                    and confirmed != last_saved_plate
                    and (now - last_saved_time) > COOLDOWN
                ):
                    ts = time.strftime("%Y-%m-%d %H:%M:%S")
                    save_plate(CSV_PATH, confirmed, ts)
                    last_saved_plate = confirmed
                    last_saved_time  = now

            elif raw_text:
                # show raw unvalidated OCR for debugging
                x = min(int(np.max(box[:, 0])) - 300, vis.shape[1] - 250)
                y = min(int(np.max(box[:, 1])) + 25,  vis.shape[0] - 10)
                cv2.putText(vis, f"OCR: {raw_text}", (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

            cv2.imshow("Aligned Plate", plate_img)
            status_msg, status_color = "Pipeline active", (0, 255, 0)
        else:
            plate_buffer.clear()
            status_msg, status_color = "Searching for plate...", (0, 200, 255)

        cv2.putText(vis, status_msg,         (20, 40),  cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color,     2)
        cv2.putText(vis, "Press q to quit",  (20, 75),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255),  2)

        cv2.imshow("ANPR — Full Pipeline", vis)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\nSession ended. Results saved to:", CSV_PATH)


if __name__ == "__main__":
    main()