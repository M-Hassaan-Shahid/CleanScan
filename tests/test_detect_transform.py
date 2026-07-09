import cv2
import numpy as np
import pytest

from app.core.detect import detect_document, order_corners
from app.core.transform import deskew, enhance, process_page, warp_perspective
from tests.conftest import make_document_photo


def test_order_corners_any_input_order():
    pts = [[100, 100], [400, 90], [410, 500], [90, 510]]
    for perm in ([0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0]):
        ordered = order_corners(np.array([pts[i] for i in perm], dtype=np.float32))
        assert ordered[0].tolist() == [100, 100]   # TL
        assert ordered[2].tolist() == [410, 500]   # BR


def test_detection_close_to_truth(document_photo):
    photo, truth = document_photo
    detection = detect_document(photo)
    assert detection.found
    # Each detected corner within 4% of the image diagonal of the truth.
    diag = np.hypot(*photo.shape[:2])
    ordered_truth = order_corners(truth)
    err = np.linalg.norm(detection.corners - ordered_truth, axis=1).max()
    assert err < diag * 0.04, f"corner error {err:.0f}px"


def test_detection_fallback_on_blank():
    blank = np.full((400, 600, 3), 128, dtype=np.uint8)
    detection = detect_document(blank)
    assert not detection.found
    assert detection.corners[2].tolist() == [599, 399]  # full frame


def test_warp_straightens_rotation(document_photo):
    photo, truth = document_photo
    warped = warp_perspective(photo, truth)
    # The warped page must be mostly white paper (desk was dark).
    assert warped.mean() > 170
    # And roughly the page's aspect ratio (420x560 → 0.75).
    h, w = warped.shape[:2]
    assert 0.6 < w / h < 0.9


def test_deskew_reduces_tilt():
    photo, truth = make_document_photo(angle_deg=0)
    page = warp_perspective(photo, truth)
    tilted = cv2.warpAffine(
        page,
        cv2.getRotationMatrix2D((page.shape[1] / 2, page.shape[0] / 2), 4, 1),
        (page.shape[1], page.shape[0]),
        borderMode=cv2.BORDER_REPLICATE,
    )
    fixed = deskew(tilted)

    def tilt_of(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 60,
                                minLineLength=img.shape[1] // 4, maxLineGap=8)
        angles = [np.degrees(np.arctan2(y2 - y1, x2 - x1))
                  for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4)
                  if abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) < 15]
        return abs(np.median(angles)) if angles else 0.0

    assert tilt_of(fixed) < tilt_of(tilted)
    assert tilt_of(fixed) < 1.5


@pytest.mark.parametrize("filter_name", ["bw", "gray", "color"])
def test_filters_return_bgr(document_photo, filter_name):
    photo, truth = document_photo
    page = warp_perspective(photo, truth)
    out = enhance(page, filter_name)
    assert out.shape == page.shape
    assert out.dtype == np.uint8


def test_bw_filter_binarizes(document_photo):
    photo, truth = document_photo
    out = enhance(warp_perspective(photo, truth), "bw")
    values = np.unique(out)
    assert values.min() == 0 and values.max() == 255


def test_unknown_filter():
    with pytest.raises(ValueError):
        enhance(np.zeros((10, 10, 3), np.uint8), "sepia")


def test_full_page_pipeline(document_photo):
    photo, truth = document_photo
    out = process_page(photo, truth, "bw")
    assert out.mean() > 150  # mostly white page, dark text
