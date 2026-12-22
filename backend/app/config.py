from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_storage_dir() -> Path:
    return REPO_ROOT / "storage"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VIETDUB_",
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VietDub AI"
    app_version: str = "1.0.0"

    host: str = "127.0.0.1"
    port: int = 8000

    storage_dir: Path = Field(default_factory=_default_storage_dir)
    database_path: Optional[Path] = None

    max_upload_mb: int = 4096
    max_concurrent_jobs: int = 1
    max_chunk_workers: int = 2
    default_chunk_seconds: int = 900
    default_overlap_seconds: int = 10
    temp_retention_hours: int = 24

    ffmpeg_path: str = ""
    ffprobe_path: str = ""
    ytdlp_path: str = ""

    cors_origins: str = "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:4173,http://localhost:4173"

    @property
    def resolved_storage_dir(self) -> Path:
        p = Path(self.storage_dir)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        return p

    @property
    def resolved_database_path(self) -> Path:
        if self.database_path:
            p = Path(self.database_path)
            if not p.is_absolute():
                p = (REPO_ROOT / p).resolve()
            return p
        return self.resolved_storage_dir / "vietdub.db"

    @property
    def uploads_dir(self) -> Path:
        return self.resolved_storage_dir / "uploads"

    @property
    def media_dir(self) -> Path:
        return self.resolved_storage_dir / "media"

    @property
    def audio_dir(self) -> Path:
        return self.resolved_storage_dir / "audio"

    @property
    def chunks_dir(self) -> Path:
        return self.resolved_storage_dir / "chunks"

    @property
    def subtitles_dir(self) -> Path:
        return self.resolved_storage_dir / "subtitles"

    @property
    def exports_dir(self) -> Path:
        return self.resolved_storage_dir / "exports"

    @property
    def temp_dir(self) -> Path:
        return self.resolved_storage_dir / "temp"

    @property
    def dubbing_dir(self) -> Path:
        return self.resolved_storage_dir / "dubbing"

    @property
    def tts_models_cache_dir(self) -> Path:
        return self.resolved_storage_dir / "tts_models" / "hf_cache"

    @property
    def speaker_models_dir(self) -> Path:
        return self.resolved_storage_dir / "speaker_models"

    @property
    def tts_venv_dir(self) -> Path:
        return (REPO_ROOT / "backend" / ".venv_tts").resolve()

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_storage_dirs(self) -> None:
        for d in (
            self.resolved_storage_dir,
            self.uploads_dir,
            self.media_dir,
            self.audio_dir,
            self.chunks_dir,
            self.subtitles_dir,
            self.exports_dir,
            self.temp_dir,
            self.dubbing_dir,
            self.tts_models_cache_dir,
            self.speaker_models_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


def _find_winget_binary(name: str) -> Optional[str]:
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if not local_app_data:
        return None
    links_candidate = Path(local_app_data) / "Microsoft" / "WinGet" / "Links" / name
    if links_candidate.is_file():
        return str(links_candidate)

    packages_dir = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
    if packages_dir.is_dir():
        for found in packages_dir.rglob(name):
            if found.is_file():
                return str(found)
    return None


def resolve_binary(configured_path: str, binary_names: List[str], extra_candidates: Optional[List[Path]] = None) -> Optional[str]:
    if configured_path:
        p = Path(configured_path)
        if p.is_file():
            return str(p)
        which_cfg = shutil.which(configured_path)
        if which_cfg:
            return which_cfg

    for name in binary_names:
        found = shutil.which(name)
        if found:
            return found

    if extra_candidates:
        for cand in extra_candidates:
            if cand.is_file():
                return str(cand)

    for name in binary_names:
        if os.name == "nt" and name.lower().endswith(".exe"):
            wg = _find_winget_binary(name)
            if wg:
                return wg

    return None


def get_ffmpeg_path(settings: Optional[Settings] = None) -> Optional[str]:
    cfg = settings or get_settings()
    return resolve_binary(cfg.ffmpeg_path, ["ffmpeg.exe", "ffmpeg"])


def get_ffprobe_path(settings: Optional[Settings] = None) -> Optional[str]:
    cfg = settings or get_settings()
    return resolve_binary(cfg.ffprobe_path, ["ffprobe.exe", "ffprobe"])


def get_ytdlp_path(settings: Optional[Settings] = None) -> Optional[str]:
    cfg = settings or get_settings()
    venv_scripts = Path(__file__).resolve().parents[1] / ".venv" / "Scripts" / "yt-dlp.exe"
    return resolve_binary(cfg.ytdlp_path, ["yt-dlp.exe", "yt-dlp"], [venv_scripts])


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_storage_dirs()
    return settings
