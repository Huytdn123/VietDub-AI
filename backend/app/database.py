from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    pass


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def _configure_sqlite_pragma(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.execute("PRAGMA busy_timeout=10000;")
    cursor.close()


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        settings = get_settings()
        settings.ensure_storage_dirs()
        db_url = f"sqlite:///{settings.resolved_database_path.as_posix()}"
        _engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            pool_pre_ping=True,
        )
        event.listen(_engine, "connect", _configure_sqlite_pragma)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            bind=get_engine(),
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
    return _SessionLocal


def reset_database_engine() -> None:
    """Used in tests when overriding database path."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None


def _ensure_column_migrations(engine: Engine) -> None:
    with engine.begin() as conn:
        media_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(media_files)").fetchall()}
        if "has_burned_in_subtitles" not in media_cols:
            conn.exec_driver_sql(
                "ALTER TABLE media_files ADD COLUMN has_burned_in_subtitles BOOLEAN NOT NULL DEFAULT 0"
            )
        if "ocr_probe_json" not in media_cols:
            conn.exec_driver_sql(
                "ALTER TABLE media_files ADD COLUMN ocr_probe_json TEXT NOT NULL DEFAULT '{}'"
            )
        proj_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(projects)").fetchall()}
        if "subtitle_style_json" not in proj_cols:
            conn.exec_driver_sql(
                "ALTER TABLE projects ADD COLUMN subtitle_style_json TEXT NOT NULL DEFAULT '{}'"
            )
        seg_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(subtitle_segments)").fetchall()}
        if "region_id" not in seg_cols:
            conn.exec_driver_sql(
                "ALTER TABLE subtitle_segments ADD COLUMN region_id TEXT NOT NULL DEFAULT 'default'"
            )
        if "bbox_json" not in seg_cols:
            conn.exec_driver_sql(
                "ALTER TABLE subtitle_segments ADD COLUMN bbox_json TEXT"
            )
        if "style_override_json" not in seg_cols:
            conn.exec_driver_sql(
                "ALTER TABLE subtitle_segments ADD COLUMN style_override_json TEXT"
            )

        tbls = {
            row[0]
            for row in conn.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "dubbing_projects" in tbls:
            dp_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(dubbing_projects)").fetchall()}
            if "legacy_gemini_migrated" not in dp_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE dubbing_projects ADD COLUMN legacy_gemini_migrated BOOLEAN NOT NULL DEFAULT 0"
                )
            # Migrate legacy Gemini TTS project rows to Local TTS without deleting history/segments.
            conn.exec_driver_sql(
                """
                UPDATE dubbing_projects
                SET provider = 'vieneu',
                    model_id = 'v3-turbo-int8',
                    default_voice_id = 'Hải Đăng',
                    legacy_gemini_migrated = 1
                WHERE lower(provider) = 'gemini' OR lower(model_id) LIKE '%gemini%'
                """
            )
        if "dubbing_speakers" in tbls:
            ds_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(dubbing_speakers)").fetchall()}
            if "provider_id" not in ds_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE dubbing_speakers ADD COLUMN provider_id VARCHAR(32) NOT NULL DEFAULT 'vieneu'"
                )
            if "model_id" not in ds_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE dubbing_speakers ADD COLUMN model_id VARCHAR(128) NOT NULL DEFAULT 'v3-turbo-int8'"
                )
            if "reference_audio_path" not in ds_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE dubbing_speakers ADD COLUMN reference_audio_path TEXT"
                )
            if "voice_inconsistency_warning" not in ds_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE dubbing_speakers ADD COLUMN voice_inconsistency_warning TEXT"
                )
            conn.exec_driver_sql(
                """
                UPDATE dubbing_speakers
                SET provider_id = 'vieneu',
                    model_id = 'v3-turbo-int8',
                    voice_id = 'Hải Đăng'
                WHERE voice_id IN ('Aoede', 'Charon', 'Fenrir', 'Kore', 'Puck', 'Leda', 'Orus', 'Zephyr')
                   OR lower(provider_id) = 'gemini'
                """
            )
        if "dubbing_segments" in tbls:
            # Preserve completed/synced legacy cached audio files on disk for reference while marking
            # un-generated legacy Gemini segments cleanly for Local TTS.
            conn.exec_driver_sql(
                """
                UPDATE dubbing_segments
                SET provider = 'vieneu',
                    model_id = 'v3-turbo-int8',
                    voice_id = 'Hải Đăng',
                    sync_warning = CASE
                        WHEN generation_status = 'SYNCED' THEN COALESCE(sync_warning, 'LEGACY_GEMINI_AUDIO_KEPT')
                        ELSE sync_warning
                    END
                WHERE lower(provider) = 'gemini' OR lower(model_id) LIKE '%gemini%'
                """
            )


def init_db() -> None:
    from app import models  # noqa: F401

    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    _ensure_column_migrations(engine)


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
