"""Integration test with the real easyocr engine.

Downloads detection + recognition models (~100 MB) on first run;
skipped cleanly when that fails (offline CI).
"""
import pytest


@pytest.fixture(scope="module")
def engine():
    from app.core.ocr import EasyOCR

    try:
        eng = EasyOCR("english")
        eng._reader()  # trigger model load now so failures skip, not error
        return eng
    except Exception as exc:
        pytest.skip(f"easyocr models unavailable: {exc}")


def test_reads_printed_english(engine, printed_text_image):
    words = engine.read(printed_text_image)
    text = " ".join(w.text.upper() for w in words)
    assert "INVOICE" in text
    assert "4500" in text
    for w in words:
        assert len(w.box) == 4
        assert 0 < w.confidence <= 1
