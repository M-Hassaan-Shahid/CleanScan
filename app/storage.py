"""Ephemeral scan sessions — the web-MVP version of 'local-first'.

Pages live in a per-session directory that auto-deletes after 30
minutes; nothing persists and no account exists. (The mobile app phase
keeps files on-device instead.)
"""
import shutil
import time
import uuid
from pathlib import Path

TTL_MINUTES = 30

_BASE = Path(__file__).resolve().parent.parent / "data" / "scans"


def _session_dir(session_id: str) -> Path:
    if not (len(session_id) == 32 and all(c in "0123456789abcdef" for c in session_id)):
        raise KeyError(session_id)
    return _BASE / session_id


def create_session() -> str:
    session_id = uuid.uuid4().hex
    _session_dir(session_id).mkdir(parents=True, exist_ok=True)
    return session_id


def session_path(session_id: str, filename: str) -> Path:
    directory = _session_dir(session_id)
    if not directory.is_dir():
        raise KeyError(f"Scan session {session_id} not found or expired.")
    return directory / Path(filename).name


def list_pages(session_id: str) -> list[Path]:
    directory = _session_dir(session_id)
    if not directory.is_dir():
        raise KeyError(f"Scan session {session_id} not found or expired.")
    return sorted(directory.glob("page_*.png"))


def cleanup_expired(ttl_minutes: int = TTL_MINUTES) -> int:
    if not _BASE.is_dir():
        return 0
    cutoff = time.time() - ttl_minutes * 60
    removed = 0
    for entry in _BASE.iterdir():
        if entry.is_dir() and entry.stat().st_mtime < cutoff:
            shutil.rmtree(entry, ignore_errors=True)
            removed += 1
    return removed
