"""Scan-session API: detect, process pages, export a searchable PDF."""
import json

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from app import storage
from app.core import detect, transform
from app.core.ocr import LANGUAGE_SETS, EasyOCR, MockOCR, OCREngine

router = APIRouter(prefix="/api")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

# Swapped to MockOCR in tests; EasyOCR loads its model lazily.
_ocr_factory = EasyOCR


def _decode(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Could not read the image — use a JPG or PNG photo.")
    # Bound the working size: phone photos at 12MP don't help edge detection.
    h, w = image.shape[:2]
    if max(h, w) > 2600:
        scale = 2600 / max(h, w)
        image = cv2.resize(image, (round(w * scale), round(h * scale)))
    return image


@router.post("/session")
def new_session():
    storage.cleanup_expired()
    return {"session_id": storage.create_session()}


@router.post("/session/{session_id}/detect")
async def detect_page(session_id: str, file: UploadFile = File(...)):
    """Store the raw photo, return detected corners + a preview."""
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Photo exceeds the 20 MB limit.")
    image = _decode(data)

    try:
        pending = storage.session_path(session_id, "pending.png")
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    cv2.imwrite(str(pending), image)

    detection = detect.detect_document(image)
    ok, preview = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])
    import base64

    return {
        "corners": detection.as_list(),
        "auto_detected": detection.found,
        "width": image.shape[1],
        "height": image.shape[0],
        "preview_jpeg_base64": base64.b64encode(preview.tobytes()).decode(),
    }


@router.post("/session/{session_id}/page")
def add_page(
    session_id: str,
    corners: str = Form(...),          # JSON [[x,y] x4]
    filter_name: str = Form("bw"),
):
    """Process the pending photo with the confirmed corners; save as a page."""
    try:
        pending = storage.session_path(session_id, "pending.png")
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    if not pending.is_file():
        raise HTTPException(409, "Upload a photo for this page first.")

    try:
        quad = json.loads(corners)
        quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    except (ValueError, TypeError):
        raise HTTPException(400, "Corners must be four [x, y] points.")

    image = cv2.imread(str(pending))
    try:
        processed = transform.process_page(image, quad, filter_name)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    page_number = len(storage.list_pages(session_id)) + 1
    page_path = storage.session_path(session_id, f"page_{page_number:03d}.png")
    cv2.imwrite(str(page_path), processed)
    pending.unlink(missing_ok=True)

    ok, thumb = cv2.imencode(".jpg", cv2.resize(
        processed, (0, 0), fx=min(1, 300 / processed.shape[1]),
        fy=min(1, 300 / processed.shape[1]),
    ), [cv2.IMWRITE_JPEG_QUALITY, 70])
    import base64

    return {
        "page_number": page_number,
        "page_count": page_number,
        "thumb_jpeg_base64": base64.b64encode(thumb.tobytes()).decode(),
    }


@router.get("/session/{session_id}/pages")
def pages(session_id: str):
    try:
        return {"page_count": len(storage.list_pages(session_id))}
    except KeyError as exc:
        raise HTTPException(404, str(exc))


@router.post("/session/{session_id}/export")
def export_pdf(
    session_id: str,
    ocr_enabled: bool = Form(True),
    language_set: str = Form("urdu_english"),
):
    from app.core.pdfout import build_pdf

    try:
        page_files = storage.list_pages(session_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    if not page_files:
        raise HTTPException(409, "Scan at least one page before exporting.")
    if language_set not in LANGUAGE_SETS:
        raise HTTPException(400, f"Unknown language set '{language_set}'.")

    engine: OCREngine = _ocr_factory(language_set) if ocr_enabled else MockOCR()
    assembled = []
    for path in page_files:
        image = cv2.imread(str(path))
        words = engine.read(image) if ocr_enabled else []
        assembled.append((image, words))

    pdf = build_pdf(assembled)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="cleanscan.pdf"'},
    )
