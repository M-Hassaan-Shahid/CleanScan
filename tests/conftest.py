import cv2
import numpy as np
import pytest


def make_document_photo(
    angle_deg: float = 8.0,
    bg_color=(70, 60, 55),
    size=(1000, 750),
    text_lines: int = 8,
):
    """Synthetic 'phone photo': a white page with text lines on a dark
    desk, rotated by ``angle_deg``. Returns (photo_bgr, true_corners)."""
    w, h = size
    photo = np.full((h, w, 3), bg_color, dtype=np.uint8)
    noise = np.random.default_rng(7).integers(-8, 8, (h, w, 3))
    photo = (photo.astype(int) + noise).clip(0, 255).astype(np.uint8)

    # The page in its own coordinates.
    pw, ph = 420, 560
    page = np.full((ph, pw, 3), 245, dtype=np.uint8)
    for i in range(text_lines):
        y = 60 + i * 60
        cv2.rectangle(page, (40, y), (pw - 40, y + 16), (40, 40, 45), -1)

    # Rotate and paste onto the desk.
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D((pw / 2, ph / 2), angle_deg, 1.0)
    matrix[0, 2] += center[0] - pw / 2
    matrix[1, 2] += center[1] - ph / 2
    mask = cv2.warpAffine(np.full((ph, pw), 255, np.uint8), matrix, (w, h))
    warped = cv2.warpAffine(page, matrix, (w, h))
    photo[mask > 128] = warped[mask > 128]

    page_corners = np.array(
        [[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32
    )
    ones = np.hstack([page_corners, np.ones((4, 1), dtype=np.float32)])
    true_corners = (matrix @ ones.T).T
    return photo, true_corners.astype(np.float32)


@pytest.fixture
def document_photo():
    return make_document_photo()


@pytest.fixture
def printed_text_image():
    """Clean printed English text, for the real-OCR integration test."""
    img = np.full((200, 800, 3), 255, dtype=np.uint8)
    cv2.putText(img, "INVOICE TOTAL 4500", (40, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(img, "CleanScan test page", (40, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3, cv2.LINE_AA)
    return img
