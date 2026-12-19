from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from typing import Any, Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

logger = logging.getLogger(__name__)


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


def close_database_cleanly(
    *,
    max_retries: int = 3,
    retry_delay_sec: float = 0.25,
) -> dict[str, Any]:
    """Dispose pooled SQLAlchemy connections, then checkpoint WAL on a dedicated SQLite connection.

    Returns a status dict: {ok, busy, log, checkpointed, error}.
    Does not swallow exceptions silently and never manually deletes -wal/-shm files.
    """
    import time

    global _engine
    db_path = None
    if _engine is not None and _engine.url.database:
        from pathlib import Path

        db_path = Path(_engine.url.database)
    else:
        db_path = get_settings().resolved_database_path

    # 1. Dispose all pooled SQLAlchemy connections before checkpointing so this process
    #    holds zero active readers/writers against the WAL file.
    reset_database_engine()

    if db_path is None or str(db_path) == ":memory:" or not db_path.is_file():
        return {"ok": True, "busy": 0, "log": 0, "checkpointed": 0, "error": None}

    last_result: dict[str, Any] = {
        "ok": False,
        "busy": -1,
        "log": -1,
        "checkpointed": -1,
        "error": None,
    }
    attempts = max(1, int(max_retries))
    for attempt in range(1, attempts + 1):
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
            row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
            if row is None or len(row) < 3:
                last_result = {
                    "ok": False,
                    "busy": -1,
                    "log": -1,
                    "checkpointed": -1,
                    "error": f"Unexpected wal_checkpoint result: {row!r}",
                }
                logger.error("SQLite WAL checkpoint returned unexpected result on attempt %d/%d: %r", attempt, attempts, row)
            else:
                busy, log_frames, checkpointed = int(row[0]), int(row[1]), int(row[2])
                completed = busy == 0 and checkpointed >= log_frames
                last_result = {
                    "ok": completed,
                    "busy": busy,
                    "log": log_frames,
                    "checkpointed": checkpointed,
                    "error": None if completed else f"busy={busy}, log={log_frames}, checkpointed={checkpointed}",
                }
                if completed:
                    logger.info(
                        "SQLite WAL checkpoint completed (busy=%d, log=%d, checkpointed=%d, attempt=%d/%d).",
                        busy,
                        log_frames,
                        checkpointed,
                        attempt,
                        attempts,
                    )
                    return last_result
                logger.warning(
                    "SQLite WAL checkpoint incomplete on attempt %d/%d (busy=%d, log=%d, checkpointed=%d).",
                    attempt,
                    attempts,
                    busy,
                    log_frames,
                    checkpointed,
                )
        except Exception as exc:
            last_result = {
                "ok": False,
                "busy": -1,
                "log": -1,
                "checkpointed": -1,
                "error": str(exc),
            }
            logger.error("SQLite WAL checkpoint failed on attempt %d/%d: %s", attempt, attempts, exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception as close_exc:
                    logger.warning("Failed to close SQLite checkpoint connection: %s", close_exc)
        if attempt < attempts:
            time.sleep(max(0.05, retry_delay_sec))

    logger.error("SQLite WAL checkpoint did not complete cleanly after %d attempts: %s", attempts, last_result)
    return last_result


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
        if "provider_settings" in tbls:
            row = conn.exec_driver_sql(
                "SELECT value_json FROM provider_settings WHERE key = 'app_settings'"
            ).fetchone()
            if row and row[0]:
                try:
                    import json as _json

                    cfg_obj = _json.loads(row[0])
                    if isinstance(cfg_obj, dict):
                        changed_cfg = False
                        if cfg_obj.get("subtitle_max_chars_per_line") == 42:
                            cfg_obj["subtitle_max_chars_per_line"] = 54
                            changed_cfg = True
                        ass_obj = cfg_obj.get("ass_style")
                        if isinstance(ass_obj, dict) and ass_obj.get("max_width_percent") == 78:
                            ass_obj["max_width_percent"] = 92
                            changed_cfg = True
                        if changed_cfg:
                            conn.exec_driver_sql(
                                "UPDATE provider_settings SET value_json = :vj WHERE key = 'app_settings'",
                                {"vj": _json.dumps(cfg_obj, ensure_ascii=False)},
                            )
                except Exception:
                    pass
        if "provider_settings" in tbls:
            # One-time voice library curation (25 -> 10 balanced voices); users can still restore any hidden voice.
            row = conn.exec_driver_sql(
                "SELECT value_json FROM provider_settings WHERE key = 'app_settings'"
            ).fetchone()
            if row and row[0]:
                try:
                    import json as _json

                    from app.providers.tts.voice_registry import DEFAULT_DISABLED_VIENEU_VOICE_IDS

                    cfg_obj = _json.loads(row[0])
                    if isinstance(cfg_obj, dict):
                        local_tts = cfg_obj.get("local_tts")
                        if not isinstance(local_tts, dict):
                            local_tts = {}
                            cfg_obj["local_tts"] = local_tts
                        if not local_tts.get("voice_curation_v1"):
                            existing_disabled = [str(x) for x in (local_tts.get("disabled_voice_ids") or []) if x]
                            merged_disabled = list(existing_disabled)
                            for vid in DEFAULT_DISABLED_VIENEU_VOICE_IDS:
                                if vid not in merged_disabled:
                                    merged_disabled.append(vid)
                            local_tts["disabled_voice_ids"] = merged_disabled
                            local_tts["voice_curation_v1"] = True
                            conn.exec_driver_sql(
                                "UPDATE provider_settings SET value_json = :vj WHERE key = 'app_settings'",
                                {"vj": _json.dumps(cfg_obj, ensure_ascii=False)},
                            )
                except Exception:
                    pass
        if "projects" in tbls:
            rows = conn.exec_driver_sql("SELECT id, subtitle_style_json FROM projects").fetchall()
            for pid, raw_style in rows:
                if not raw_style:
                    continue
                try:
                    import json as _json

                    sobj = _json.loads(raw_style)
                    if isinstance(sobj, dict) and sobj.get("max_width_percent") == 78:
                        sobj["max_width_percent"] = 92
                        conn.exec_driver_sql(
                            "UPDATE projects SET subtitle_style_json = :sj WHERE id = :pid",
                            {"sj": _json.dumps(sobj, ensure_ascii=False), "pid": pid},
                        )
                except Exception:
                    pass
        if "subtitle_segments" in tbls:
            bad_bboxes = conn.exec_driver_sql(
                "SELECT id, original_text, bbox_json FROM subtitle_segments WHERE bbox_json IS NOT NULL"
            ).fetchall()
            for seg_id, orig_txt, raw_bb in bad_bboxes:
                try:
                    import json as _json

                    bb = _json.loads(raw_bb)
                    if isinstance(bb, dict):
                        bh = float(bb.get("h", 0.0))
                        lines = [ln for ln in str(orig_txt or "").splitlines() if ln.strip()]
                        if bh > 0.35 and len(lines) <= 3:
                            conn.exec_driver_sql(
                                "UPDATE subtitle_segments SET bbox_json = NULL WHERE id = :sid",
                                {"sid": seg_id},
                            )
                except Exception:
                    pass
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
            dseg_cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(dubbing_segments)").fetchall()}
            if "prosody_json" not in dseg_cols:
                conn.exec_driver_sql(
                    "ALTER TABLE dubbing_segments ADD COLUMN prosody_json TEXT"
                )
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
        if "subtitle_segments" in tbls:
            conn.exec_driver_sql(
                "CREATE INDEX IF NOT EXISTS ix_subtitle_segments_track_idx ON subtitle_segments(track_id, segment_index)"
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
