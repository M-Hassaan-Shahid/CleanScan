import io
import json

import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.core.ocr import MockOCR, Word
from app.core.pdfout import build_pdf
from app.main import app
from tests.conftest import make_document_photo

client = TestClient(app)


@pytest.fixture(autouse=True)
def mock_ocr(monkeypatch):
    words = [
        Word("BIJLI", [[50, 40], [200, 40], [200, 80], [50, 80]], 0.95),
        Word("بجلی کا بل", [[220, 40], [420, 40], [420, 80], [220, 80]], 0.9),
    ]
    monkeypatch.setattr(routes, "_ocr_factory", lambda lang: MockOCR(words))


def _photo_bytes() -> bytes:
    import cv2

    photo, _ = make_document_photo()
    ok, enc = cv2.imencode(".jpg", photo)
    return enc.tobytes()


def test_pdf_has_invisible_searchable_text():
    page = np.full((400, 600, 3), 250, dtype=np.uint8)
    words = [Word("SEARCHME", [[100, 100], [300, 100], [300, 140], [100, 140]], 0.9)]
    pdf = build_pdf([(page, words)])
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        assert doc.page_count == 1
        assert "SEARCHME" in doc[0].get_text()


def test_pdf_multi_page_order():
    p1 = np.full((200, 300, 3), 250, dtype=np.uint8)
    p2 = np.full((200, 300, 3), 250, dtype=np.uint8)
    pdf = build_pdf([
        (p1, [Word("FIRST", [[10, 10], [90, 10], [90, 30], [10, 30]], 0.9)]),
        (p2, [Word("SECOND", [[10, 10], [90, 10], [90, 30], [10, 30]], 0.9)]),
    ])
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        assert doc.page_count == 2
        assert "FIRST" in doc[0].get_text()
        assert "SECOND" in doc[1].get_text()


def test_pdf_empty_rejected():
    with pytest.raises(ValueError):
        build_pdf([])


def test_full_session_flow():
    session = client.post("/api/session").json()["session_id"]

    detected = client.post(
        f"/api/session/{session}/detect",
        files={"file": ("doc.jpg", _photo_bytes(), "image/jpeg")},
    )
    assert detected.status_code == 200, detected.text
    body = detected.json()
    assert body["auto_detected"] is True
    assert len(body["corners"]) == 4
    assert body["preview_jpeg_base64"]

    added = client.post(
        f"/api/session/{session}/page",
        data={"corners": json.dumps(body["corners"]), "filter_name": "bw"},
    )
    assert added.status_code == 200, added.text
    assert added.json()["page_count"] == 1

    exported = client.post(
        f"/api/session/{session}/export",
        data={"ocr_enabled": "true", "language_set": "urdu_english"},
    )
    assert exported.status_code == 200
    with fitz.open(stream=exported.content, filetype="pdf") as doc:
        text = doc[0].get_text()
        assert "BIJLI" in text
        # Urdu survives into the search layer. Extraction returns shaped
        # presentation-form glyphs in visual order; NFKC maps them back to
        # base characters, so compare at the character level.
        import unicodedata

        normalized = unicodedata.normalize("NFKC", text)
        assert set("بجلی") <= set(normalized)


def test_page_without_upload_conflicts():
    session = client.post("/api/session").json()["session_id"]
    resp = client.post(
        f"/api/session/{session}/page",
        data={"corners": json.dumps([[0, 0], [10, 0], [10, 10], [0, 10]])},
    )
    assert resp.status_code == 409


def test_export_empty_session_conflicts():
    session = client.post("/api/session").json()["session_id"]
    resp = client.post(f"/api/session/{session}/export", data={"ocr_enabled": "false"})
    assert resp.status_code == 409


def test_unknown_session_404():
    resp = client.post(
        "/api/session/deadbeefdeadbeefdeadbeefdeadbeef/detect",
        files={"file": ("doc.jpg", _photo_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 404


def test_bad_corners_rejected():
    session = client.post("/api/session").json()["session_id"]
    client.post(
        f"/api/session/{session}/detect",
        files={"file": ("doc.jpg", _photo_bytes(), "image/jpeg")},
    )
    resp = client.post(
        f"/api/session/{session}/page", data={"corners": "not json"}
    )
    assert resp.status_code == 400
