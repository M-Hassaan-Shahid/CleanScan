"""CleanScan — document scanner. API under /api, static UI at the root."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.api.routes import router

app = FastAPI(
    title="CleanScan",
    description="Point, scan, get a clean searchable PDF — without the ad-tech baggage.",
    version="0.1.0",
)
app.include_router(router)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "cleanscan"}


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
