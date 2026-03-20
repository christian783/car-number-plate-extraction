"""
validate.py — Regex Validation Stage
Checks that the OCR result matches the expected Rwandan plate format:
  3 letters  +  3 digits  +  1 letter   e.g. RAH972U
"""

import cv2
import numpy as np
import pytesseract
import re

MIN_AREA       = 600
AR_MIN, AR_MAX = 2.0, 8.0
W_OUT, H_OUT   = 450, 140

# Rwanda plate pattern: 3 uppercase letters, 3 digits, 1 uppercase letter
PLATE_RE = re.compile(r'[A-Z]{3}[0-9]{3}[A-Z]')

TESS_CONFIG = (
    "--psm 8 --oem 3 "
    "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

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


def read_plate_text(plate_img):
    gray   = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]
    text = pytesseract.image_to_string(thresh, config=TESS_CONFIG)
    return text.strip().replace(" ", ""), thresh


def extract_valid_plate(text):
    """
    Search for a valid plate pattern in the OCR text.
    Returns the matched string or None.
    """
    text = text.upper().replace(" ", "")
    m    = PLATE_RE.search(text)
    return m.group(0) if m else None


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera not opened.")

    print("Validation Stage running — press q to quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        vis        = frame.copy()
        candidates = find_plate_candidates(frame)
        plate_img  = None
        thresh     = None

        if candidates:
            rect      = max(candidates, key=lambda r: r[1][0] * r[1][1])
            box       = cv2.boxPoints(rect).astype(int)
            cv2.polylines(vis, [box], True, (0, 255, 0), 2)

            plate_img             = warp_plate(frame, rect)
            raw_text, thresh      = read_plate_text(plate_img)
            valid_plate           = extract_valid_plate(raw_text)

            x = min(int(np.max(box[:, 0])) - 300, vis.shape[1] - 200)
            y = min(int(np.max(box[:, 1])) + 25,  vis.shape[0] - 10)

            if valid_plate:
                cv2.putText(vis, f"VALID: {valid_plate}", (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            elif raw_text:
                cv2.putText(vis, f"OCR: {raw_text}", (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

            msg, color = "Validating OCR", (0, 255, 0)
        else:
            msg, color = "Searching for plate...", (0, 200, 255)

        cv2.putText(vis, msg,               (20, 40),  cv2.FONT_HERSHEY_SIMPLEX, 0.9, color,           2)
        cv2.putText(vis, "Press q to quit", (20, 75),  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Validation Stage", vis)
        if plate_img is not None: cv2.imshow("Aligned Plate",    plate_img)
        if thresh    is not None: cv2.imshow("Thresholded Plate", thresh)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()