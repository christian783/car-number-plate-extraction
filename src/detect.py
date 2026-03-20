"""
detect.py — Plate Detection Stage
Finds candidate number plate regions in a frame using contour analysis
and geometric filtering (area + aspect ratio).
"""

import cv2
import numpy as np

# --- Tuning parameters ---
MIN_AREA  = 600          # minimum contour area to consider
AR_MIN    = 2.0          # minimum aspect ratio (width / height)
AR_MAX    = 8.0          # maximum aspect ratio


def find_plate_candidates(frame):
    """
    Return a list of cv2.minAreaRect() tuples that look like number plates.
    Each element: ((cx, cy), (w, h), angle)
    """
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


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera not opened. Check device index or permissions.")

    print("Plate Detection running — press q to quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        vis        = frame.copy()
        candidates = find_plate_candidates(frame)

        if candidates:
            msg   = f"Plate detected ({len(candidates)} candidate(s))"
            color = (0, 255, 0)
            for rect in candidates:
                box = cv2.boxPoints(rect).astype(int)
                cv2.polylines(vis, [box], True, (0, 255, 0), 2)
        else:
            msg   = "Searching for plate..."
            color = (0, 200, 255)

        cv2.putText(vis, msg,             (20, 40),  cv2.FONT_HERSHEY_SIMPLEX, 0.9, color,           2)
        cv2.putText(vis, "Press q to quit", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Plate Detection", vis)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()