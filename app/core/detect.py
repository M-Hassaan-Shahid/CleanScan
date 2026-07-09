"""Document boundary detection.

Finds the largest plausible quadrilateral in a photo. Returns corners in
a stable order (top-left, top-right, bottom-right, bottom-left) plus a
confidence flag; when no document-like contour is found the full image
frame is returned so the UI always has something adjustable.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    corners: np.ndarray  # (4, 2) float32, TL TR BR BL, in source pixels
    found: bool          # False = fallback to the full frame

    def as_list(self) -> list[list[float]]:
        return [[float(x), float(y)] for x, y in self.corners]


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points TL, TR, BR, BL regardless of input order."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).flatten()
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def _full_frame(shape) -> np.ndarray:
    h, w = shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)


def detect_document(image_bgr: np.ndarray) -> Detection:
    h, w = image_bgr.shape[:2]
    # Work on a bounded copy for speed; map corners back afterwards.
    scale = 900 / max(h, w) if max(h, w) > 900 else 1.0
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale) if scale != 1.0 else image_bgr

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Two candidate edge maps: Canny for lit edges, adaptive threshold for
    # low-contrast paper-on-desk shots.
    candidates = []
    for edges in (
        cv2.Canny(gray, 50, 150),
        cv2.morphologyEx(
            cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 21, 5,
            ),
            cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8),
        ),
    ):
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates.extend(contours)

    img_area = small.shape[0] * small.shape[1]
    best, best_area = None, 0.0
    for contour in candidates:
        area = cv2.contourArea(contour)
        if area < img_area * 0.15 or area <= best_area:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            best, best_area = approx, area

    if best is None:
        return Detection(corners=_full_frame(image_bgr.shape), found=False)

    corners = order_corners(best.reshape(4, 2) / scale)
    corners[:, 0] = corners[:, 0].clip(0, w - 1)
    corners[:, 1] = corners[:, 1].clip(0, h - 1)
    return Detection(corners=corners, found=True)
