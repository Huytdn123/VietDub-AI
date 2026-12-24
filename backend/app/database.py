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
                "SELECT value_json FROM provider_settings WHERE key = 'app_config'"
            ).fetchone()
            if row and row[0]:
                try:
                    import json as _json

                    cfg_obj = _json.loads(row[0])
                    if isinstance(cfg_obj, dict):
                        local_tts = cfg_obj.get("local_tts")
                        if not isinstance(local_tts, dict):
                            local_tts = {}
                            cfg_obj["local_tts"] = local_tts
                        if not local_tts.get("voice_restore_all_25_v1"):
                            # Restore all 25 preset voices for multi-speaker dubbing (no voices hidden by default).
                            local_tts["disabled_voice_ids"] = []
                            local_tts["voice_curation_v1"] = True
                            local_tts["voice_restore_all_25_v1"] = True
                            conn.exec_driver_sql(
                                "UPDATE provider_settings SET value_json = :vj WHERE key = 'app_config'",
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
        # Audio-only Speaker Diarization v3 migrations (immutable speaker_uuid, voice overrides, embedding bank)
        if "dubbing_speakers" in tbls:
            ds_cols2 = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(dubbing_speakers)").fetchall()}
            speaker_new_cols = [
                ("speaker_uuid", "VARCHAR(36)"),
                ("status", "VARCHAR(24) NOT NULL DEFAULT 'auto_accepted'"),
                ("confidence", "FLOAT"),
                ("turn_count", "INTEGER NOT NULL DEFAULT 0"),
                ("total_speech_seconds", "FLOAT NOT NULL DEFAULT 0.0"),
                ("embedding_cohesion", "FLOAT"),
                ("f0_median_hz", "FLOAT"),
                ("pitch_band", "VARCHAR(16) NOT NULL DEFAULT 'unknown'"),
                ("vocal_group", "VARCHAR(24) NOT NULL DEFAULT 'uncertain'"),
                ("vocal_group_confidence", "FLOAT NOT NULL DEFAULT 0.0"),
                ("is_auto_detected", "BOOLEAN NOT NULL DEFAULT 0"),
                ("merged_into_uuid", "VARCHAR(36)"),
            ]
            for cname, ctype in speaker_new_cols:
                if cname not in ds_cols2:
                    conn.exec_driver_sql(f"ALTER TABLE dubbing_speakers ADD COLUMN {cname} {ctype}")
            # Backfill immutable UUIDs for existing speaker rows safely
            import uuid as _uuid
            null_rows = conn.exec_driver_sql(
                "SELECT id FROM dubbing_speakers WHERE speaker_uuid IS NULL OR speaker_uuid = ''"
            ).fetchall()
            for (rid,) in null_rows:
                conn.exec_driver_sql(
                    "UPDATE dubbing_speakers SET speaker_uuid = :u WHERE id = :rid",
                    {"u": str(_uuid.uuid4()), "rid": rid},
                )
            conn.exec_driver_sql(
                "CREATE INDEX IF NOT EXISTS ix_dubbing_speakers_uuid ON dubbing_speakers(speaker_uuid)"
            )
        if "dubbing_segments" in tbls:
            dseg_cols2 = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(dubbing_segments)").fetchall()}
            seg_new_cols = [
                ("speaker_uuid", "VARCHAR(36)"),
                ("voice_override_id", "VARCHAR(64)"),
                ("diarization_confidence", "FLOAT"),
                ("diarization_status", "VARCHAR(24) NOT NULL DEFAULT 'unassigned'"),
                ("diarization_turn_id", "VARCHAR(36)"),
                ("multi_speaker_overlap", "BOOLEAN NOT NULL DEFAULT 0"),
            ]
            for cname, ctype in seg_new_cols:
                if cname not in dseg_cols2:
                    conn.exec_driver_sql(f"ALTER TABLE dubbing_segments ADD COLUMN {cname} {ctype}")
            conn.exec_driver_sql(
                "CREATE INDEX IF NOT EXISTS ix_dubbing_segments_speaker_uuid ON dubbing_segments(speaker_uuid)"
            )
        if "dubbing_projects" in tbls:
            dp_cols2 = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(dubbing_projects)").fetchall()}
            for cname, ctype in [
                ("mixed_single_audio_path", "TEXT"),
                ("mixed_multi_audio_path", "TEXT"),
                ("single_updated_at", "DATETIME"),
                ("multi_updated_at", "DATETIME"),
            ]:
                if cname not in dp_cols2:
                    conn.exec_driver_sql(f"ALTER TABLE dubbing_projects ADD COLUMN {cname} {ctype}")
            import shutil as _shutil
            from pathlib import Path as _Path
            legacy_dps = conn.exec_driver_sql(
                "SELECT id, project_id, mixed_audio_path, mixed_single_audio_path FROM dubbing_projects"
            ).fetchall()
            for dp_id, _proj_id, raw_mix, raw_single in legacy_dps:
                if raw_mix and not raw_single:
                    src_p = _Path(raw_mix)
                    # Never copy a multi-speaker mix into single_voice!
                    if src_p.is_file() and src_p.name != "mixed_multi.m4a":
                        single_p = src_p.parent / "mixed_single.m4a"
                        if not single_p.is_file():
                            try:
                                _shutil.copy2(src_p, single_p)
                            except Exception:
                                single_p = src_p
                        conn.exec_driver_sql(
                            "UPDATE dubbing_projects SET mixed_single_audio_path = :p WHERE id = :id",
                            {"p": str(single_p), "id": dp_id},
                        )
        if "dubbing_speakers" in tbls:
            ds_cols3 = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(dubbing_speakers)").fetchall()}
            for cname, ctype in [
                ("voice_locked", "BOOLEAN NOT NULL DEFAULT 0"),
                ("recommended_voice_id", "VARCHAR(64)"),
                ("recommendation_confidence", "FLOAT"),
                ("recommendation_reason_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("recommendation_alternatives_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("acoustic_profile_json", "TEXT NOT NULL DEFAULT '{}'"),
            ]:
                if cname not in ds_cols3:
                    conn.exec_driver_sql(f"ALTER TABLE dubbing_speakers ADD COLUMN {cname} {ctype}")
        if "dubbing_segment_states" in tbls and "dubbing_segments" in tbls:
            existing_cnt = conn.exec_driver_sql(
                "SELECT COUNT(*) FROM dubbing_segment_states"
            ).fetchone()[0]
            if existing_cnt == 0:
                import uuid as _uuid
                legacy_rows = conn.exec_driver_sql(
                    """
                    SELECT d.id, p.project_id, d.dubbing_project_id, d.subtitle_segment_id,
                           d.voice_id, d.style, d.provider, d.model_id, d.cache_key,
                           d.audio_asset_path, d.synced_audio_path, d.audio_duration_ms,
                           d.effective_start_ms, d.effective_end_ms, d.playback_rate,
                           d.volume, d.offset_ms, d.generation_status, d.sync_warning,
                           d.error_message, d.rate_locked, d.updated_at
                    FROM dubbing_segments d
                    JOIN dubbing_projects p ON p.id = d.dubbing_project_id
                    """
                ).fetchall()
                for lr in legacy_rows:
                    conn.exec_driver_sql(
                        """
                        INSERT OR IGNORE INTO dubbing_segment_states (
                            id, dubbing_project_id, project_id, dubbing_segment_id, subtitle_segment_id,
                            mode, voice_id, style, provider, model_id, cache_key,
                            audio_asset_path, synced_audio_path, audio_duration_ms,
                            effective_start_ms, effective_end_ms, playback_rate,
                            volume, offset_ms, generation_status, sync_warning,
                            error_message, rate_locked, updated_at
                        ) VALUES (
                            :id, :dpid, :pid, :dsid, :ssid,
                            'single_voice', :vid, :sty, :prov, :mid, :ck,
                            :aap, :sap, :adms, :esms, :eems, :pr,
                            :vol, :oms, :gst, :sw, :em, :rl, :uat
                        )
                        """,
                        {
                            "id": str(_uuid.uuid4()),
                            "dpid": lr[2],
                            "pid": lr[1],
                            "dsid": lr[0],
                            "ssid": lr[3],
                            "vid": lr[4] or "Hải Đăng",
                            "sty": lr[5] or "neutral",
                            "prov": lr[6] or "vieneu",
                            "mid": lr[7] or "v3-turbo-int8",
                            "ck": lr[8],
                            "aap": lr[9],
                            "sap": lr[10],
                            "adms": lr[11],
                            "esms": lr[12],
                            "eems": lr[13],
                            "pr": float(lr[14] or 1.0),
                            "vol": float(lr[15] or 1.0),
                            "oms": int(lr[16] or 0),
                            "gst": lr[17] or "PENDING",
                            "sw": lr[18],
                            "em": lr[19],
                            "rl": 1 if lr[20] else 0,
                            "uat": lr[21],
                        },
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
