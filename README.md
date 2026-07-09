# CleanScan — Document Scanner

**Point, scan, get a clean searchable PDF — without the ad-tech baggage.**

CamScanner is the default answer, but it carries a malware-scare history, heavy
ads, and data collection. CleanScan is the clean, trustworthy alternative tuned
for the documents Pakistanis actually scan — CNIC, utility bills, bank forms,
Urdu notes — where generic English-only OCR quietly fails.

## Features

- **Auto document detection** — upload or camera-capture a photo; the page
  boundary is found automatically and shown as a draggable four-corner overlay
  you can fine-tune before processing
- **Perspective correction + deskew + enhancement** — three filters:
  crisp B&W (adaptive threshold), grayscale, and color-boosted
- **OCR tuned for mixed Urdu/Arabic + English** (easyocr) producing an
  invisible text layer — the exported PDF is *searchable*
- **Multi-page scans** combined into one PDF, pages reorderable
- **Local-first**: scans live in an ephemeral session and auto-delete after
  30 minutes; nothing requires an account

## Privacy positioning (the moat)

No ads, no tracking, no data resale — scans are processed and deleted. The
free tier's watermark and the paid tier's cloud sync (Paddle) bolt onto the
session API without touching the pipeline.

## Getting Started

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

uvicorn app.main:app --reload    # dev server on :8000
pytest                           # suite; first OCR test downloads easyocr models
```

## Project Layout

```
app/
  main.py            FastAPI entry point
  api/routes.py      Scan sessions: add page, adjust, export PDF
  core/
    detect.py        Document boundary detection (OpenCV)
    transform.py     Perspective warp, deskew, enhancement filters
    ocr.py           easyocr wrapper (ur+en), lazy model load
    pdfout.py        Multi-page searchable PDF assembly (PyMuPDF)
  storage.py         Ephemeral scan sessions (30-min auto-delete)
static/              Capture / review / export UI
tests/               Synthetic document photos; OCR integration test
```
