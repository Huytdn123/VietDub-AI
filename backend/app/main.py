from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import close_database_cleanly, init_db, session_scope
from app.pipeline.dubbing_worker import dubbing_job_manager
from app.pipeline.export_worker import export_job_manager
from app.pipeline.speaker_worker import speaker_job_manager
from app.pipeline.worker import job_manager, ocr_preview_manager
from app.providers.tts.local_tts_manager import local_tts_manager
from app.routers import dubbing, health, jobs, projects, providers, reviews, speakers, subtitles
from app.services.cleanup_service import purge_orphaned_project_storage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def shutdown_background_services(timeout_sec: float = 5.0) -> dict[str, object]:
    """Stop accepting new work, drain executors, stop TTS worker, and checkpoint/close SQLite."""
    logger.info("Starting graceful backend shutdown...")
    results: dict[str, object] = {}

    # 1-3. Stop accepting new tasks, signal active jobs to stop/pause, and wait for executors.
    results["ocr_preview_drained"] = ocr_preview_manager.shutdown(timeout_sec=timeout_sec)
    results["job_manager_drained"] = job_manager.shutdown(timeout_sec=timeout_sec)
    results["export_manager_drained"] = export_job_manager.shutdown(timeout_sec=timeout_sec)
    results["speaker_manager_drained"] = speaker_job_manager.shutdown(timeout_sec=timeout_sec)
    results["dubbing_manager_drained"] = dubbing_job_manager.shutdown(timeout_sec=timeout_sec)

    # Stop the external Local TTS subprocess after dubbing workers exit.
    try:
        local_tts_manager.stop_worker()
        results["local_tts_stopped"] = True
    except Exception as exc:
        logger.warning("Failed to stop Local TTS worker cleanly: %s", exc)
        results["local_tts_stopped"] = False

    # 4-8. Dispose SQLAlchemy pool, checkpoint WAL on dedicated connection, and close it.
    db_result = close_database_cleanly()
    results["database"] = db_result
    logger.info("Graceful backend shutdown finished: %s", results)
    return results


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.ensure_storage_dirs()
    init_db()
    ocr_preview_manager.ensure_ready()
    job_manager.ensure_ready()
    export_job_manager.ensure_ready()
    speaker_job_manager.ensure_ready()
    dubbing_job_manager.ensure_ready()
    local_tts_manager.register_heavy_export_checker(export_job_manager.has_active_exports)
    job_manager.recover_interrupted_jobs()
    export_job_manager.recover_interrupted_jobs()
    speaker_job_manager.recover_interrupted_jobs()
    dubbing_job_manager.recover_interrupted_jobs()
    with session_scope() as db:
        purge_orphaned_project_storage(db, settings=settings)
    try:
        yield
    finally:
        shutdown_background_services(timeout_sec=5.0)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="VietDub AI — Local AI Video Subtitle Generator & Vietnamese Translator",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(projects.router)
    app.include_router(jobs.router)
    app.include_router(subtitles.router)
    app.include_router(reviews.router)
    app.include_router(providers.router)
    app.include_router(dubbing.router)
    app.include_router(speakers.router)

    return app


app = create_app()
