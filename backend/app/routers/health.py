from __future__ import annotations

import importlib.util

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_ffmpeg_path, get_ffprobe_path, get_settings
from app.database import get_db
from app.providers.tts.local_tts_manager import local_tts_manager
from app.security.secrets import get_gemini_key_status

router = APIRouter(prefix="/api", tags=["health"])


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
