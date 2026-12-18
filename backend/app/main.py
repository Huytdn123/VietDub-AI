from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.database import close_database_cleanly, init_db, session_scope
from app.pipeline.dubbing_worker import dubbing_job_manager
from app.pipeline.export_worker import export_job_manager
from app.pipeline.worker import job_manager
from app.providers.tts.local_tts_manager import local_tts_manager
from app.routers import dubbing, health, jobs, projects, providers, reviews, subtitles
from app.services.cleanup_service import purge_orphaned_project_storage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.ensure_storage_dirs()
    init_db()
    local_tts_manager.register_heavy_export_checker(export_job_manager.has_active_exports)
    job_manager.recover_interrupted_jobs()
    export_job_manager.recover_interrupted_jobs()
    dubbing_job_manager.recover_interrupted_jobs()
    with session_scope() as db:
        purge_orphaned_project_storage(db, settings=settings)
    yield
    local_tts_manager.stop_worker()
    close_database_cleanly()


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

    return app


app = create_app()
