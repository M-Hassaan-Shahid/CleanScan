"""Perspective correction, deskew, and enhancement filters."""
import cv2
import numpy as np

from app.core.detect import order_corners

FILTERS = ("bw", "gray", "color")


def warp_perspective(image_bgr: np.ndarray, corners) -> np.ndarray:
    """Rectify the quadrilateral ``corners`` into a straight-on view."""
    rect = order_corners(np.asarray(corners, dtype=np.float32))
    (tl, tr, br, bl) = rect

    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    width, height = max(width, 10), max(height, 10)

    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image_bgr, matrix, (width, height))


def deskew(image_bgr: np.ndarray, max_angle: float = 10.0) -> np.ndarray:
    """Straighten small residual rotation using the text-line angle."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=80,
        minLineLength=image_bgr.shape[1] // 4, maxLineGap=8,
    )
    if lines is None:
        return image_bgr

    angles = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) <= max_angle:  # near-horizontal text lines only
            angles.append(angle)
    if len(angles) < 3:
        return image_bgr

    rotation = float(np.median(angles))
    if abs(rotation) < 0.3:
        return image_bgr

    h, w = image_bgr.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rotation, 1.0)
    return cv2.warpAffine(
        image_bgr, matrix, (w, h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def enhance(image_bgr: np.ndarray, filter_name: str = "bw") -> np.ndarray:
    """Apply the selected scan filter. Always returns BGR."""
    if filter_name not in FILTERS:
        raise ValueError(f"Unknown filter '{filter_name}'. Use one of {FILTERS}.")

    if filter_name == "bw":
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.fastNlMeansDenoising(gray, h=10)
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 15,
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    if filter_name == "gray":
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)

    # "color": white-balance-ish brightness lift + saturation nudge
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.merge((clahe.apply(l), a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def process_page(image_bgr: np.ndarray, corners, filter_name: str = "bw") -> np.ndarray:
    """Full page pipeline: warp → deskew → enhance."""
    warped = warp_perspective(image_bgr, corners)
    straightened = deskew(warped)
    return enhance(straightened, filter_name)
