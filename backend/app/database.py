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
