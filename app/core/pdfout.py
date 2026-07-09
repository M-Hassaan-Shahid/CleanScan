"""Multi-page searchable PDF assembly.

Each processed page image becomes a PDF page; OCR words are placed as
an invisible text layer (render mode 3) at their detected positions,
which is what makes the PDF searchable and copy-pasteable.
"""
import io
from pathlib import Path

import cv2
import fitz
import numpy as np

from app.core.ocr import Word

PAGE_DPI = 150

# Helvetica has no Arabic glyphs — Urdu words would become dots in the
# search layer. Embed a Naskh font for Arabic-script words instead.
_ARABIC_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoNastaliqUrdu-Regular.ttf",
]


def _arabic_fontfile() -> str | None:
    for candidate in _ARABIC_FONT_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return None


def _is_arabic(text: str) -> bool:
    return any(0x0600 <= ord(c) <= 0x06FF or 0xFB50 <= ord(c) <= 0xFEFF for c in text)


def build_pdf(pages: list[tuple[np.ndarray, list[Word]]]) -> bytes:
    """``pages`` = [(image_bgr, ocr_words), ...] in order."""
    if not pages:
        raise ValueError("No pages to export.")

    doc = fitz.open()
    arabic_font = _arabic_fontfile()
    for image_bgr, words in pages:
        h, w = image_bgr.shape[:2]
        # Points at PAGE_DPI: 72 points per inch.
        pw, ph = w * 72 / PAGE_DPI, h * 72 / PAGE_DPI
        page = doc.new_page(width=pw, height=ph)

        ok, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise ValueError("Could not encode a page image.")
        page.insert_image(fitz.Rect(0, 0, pw, ph), stream=encoded.tobytes())

        scale = 72 / PAGE_DPI
        for word in words:
            xs = [p[0] for p in word.box]
            ys = [p[1] for p in word.box]
            x0, y0, x1, y1 = min(xs) * scale, min(ys) * scale, max(xs) * scale, max(ys) * scale
            height = max(y1 - y0, 4)
            fontsize = height * 0.85
            kwargs: dict = {}
            if _is_arabic(word.text) and arabic_font:
                kwargs = {"fontname": "notoarabic", "fontfile": arabic_font}
            try:
                page.insert_text(
                    fitz.Point(x0, y1 - height * 0.2),
                    word.text,
                    fontsize=fontsize,
                    render_mode=3,  # invisible — the searchable layer
                    **kwargs,
                )
            except Exception:
                continue  # a single unplottable word must not sink the export

    buf = io.BytesIO()
    doc.save(buf, garbage=3, deflate=True)
    doc.close()
    return buf.getvalue()
