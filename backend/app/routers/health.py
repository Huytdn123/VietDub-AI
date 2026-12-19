from __future__ import annotations

import hmac
import importlib.util
import os
from typing import Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_ffmpeg_path, get_ffprobe_path, get_settings
from app.database import get_db
from app.providers.tts.local_tts_manager import local_tts_manager
from app.security.secrets import get_gemini_key_status

router = APIRouter(prefix="/api", tags=["health"])

_shutdown_callback: Optional[Callable[[], None]] = None


def register_shutdown_callback(cb: Optional[Callable[[], None]]) -> None:
    """Register a server exit callback invoked by the loopback shutdown endpoint."""
    global _shutdown_callback
    _shutdown_callback = cb


@router.get("/health")
def health_check(db: Session = Depends(get_db)):
    settings = get_settings()
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    ffmpeg_path = get_ffmpeg_path(settings)
    ffprobe_path = get_ffprobe_path(settings)
    ytdlp_installed = importlib.util.find_spec("yt_dlp") is not None
    rapidocr_installed = importlib.util.find_spec("rapidocr") is not None
    gemini_status = get_gemini_key_status()
    tts_worker = local_tts_manager.get_status()

    return {
        "status": "ok" if db_ok else "degraded",
        "app": settings.app_name,
        "version": settings.app_version,
        "database": {"ok": db_ok},
        "tools": {
            "ffmpeg": {"available": bool(ffmpeg_path), "path": ffmpeg_path},
            "ffprobe": {"available": bool(ffprobe_path), "path": ffprobe_path},
            "yt_dlp": {"available": ytdlp_installed},
            "ocr_rapidocr": {"available": rapidocr_installed},
        },
        "providers": {
            "gemini": gemini_status,
            "local_tts": {
                "state": tts_worker["state"],
                "loaded_engine": tts_worker["loaded_engine"],
                "installed": bool((tts_worker.get("packages") or {}).get("venv_ready")),
            },
        },
    }


@router.post("/health/shutdown")
def request_graceful_shutdown(request: Request):
    """Trigger graceful server shutdown (loopback-only, requires VIETDUB_SHUTDOWN_TOKEN)."""
    expected = os.environ.get("VIETDUB_SHUTDOWN_TOKEN", "").strip()
    if not expected:
        raise HTTPException(status_code=403, detail="Graceful shutdown endpoint is disabled.")

    client_host = request.client.host if request.client else ""
    if client_host not in {"127.0.0.1", "::1", "localhost"}:
        raise HTTPException(status_code=403, detail="Loopback requests only.")

    provided = request.headers.get("X-Shutdown-Token", "").strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=403, detail="Invalid shutdown token.")

    if _shutdown_callback is None:
        raise HTTPException(status_code=409, detail="Shutdown handler is not registered.")

    _shutdown_callback()
    return {"ok": True, "message": "Graceful shutdown initiated."}
