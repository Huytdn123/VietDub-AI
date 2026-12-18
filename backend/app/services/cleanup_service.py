from __future__ import annotations

import logging
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import (
    DubbingJob,
    DubbingProject,
    DubbingSegment,
    DubbingSpeaker,
    ExportJob,
    Job,
    JobChunk,
    MediaFile,
    ProcessingLog,
    Project,
    SubtitleChangeHistory,
    SubtitleSegment,
    SubtitleSuggestion,
    SubtitleTrack,
    TranslationGlossary,
    TTSVoice,
)
from app.security.validators import sanitize_filename

logger = logging.getLogger("vietdub")

_DELETING_LOCK = threading.Lock()
_DELETING_PROJECTS: Set[str] = set()
_ACTIVE_STREAM_COUNT: Dict[str, int] = {}


def mark_project_deleting(project_id: str) -> bool:
    """Mark project_id as deleting so open video streams exit promptly. Returns True if any stream was active."""
    with _DELETING_LOCK:
        _DELETING_PROJECTS.add(project_id)
        return _ACTIVE_STREAM_COUNT.get(project_id, 0) > 0


def unmark_project_deleting(project_id: str) -> None:
    with _DELETING_LOCK:
        _DELETING_PROJECTS.discard(project_id)


def is_project_deleting(project_id: str) -> bool:
    with _DELETING_LOCK:
        return project_id in _DELETING_PROJECTS


def register_video_stream(project_id: str) -> bool:
    """Register an active video stream; returns False if project is being deleted."""
    with _DELETING_LOCK:
        if project_id in _DELETING_PROJECTS:
            return False
        _ACTIVE_STREAM_COUNT[project_id] = _ACTIVE_STREAM_COUNT.get(project_id, 0) + 1
        return True


def unregister_video_stream(project_id: str) -> None:
    with _DELETING_LOCK:
        cnt = _ACTIVE_STREAM_COUNT.get(project_id, 0)
        if cnt <= 1:
            _ACTIVE_STREAM_COUNT.pop(project_id, None)
        else:
            _ACTIVE_STREAM_COUNT[project_id] = cnt - 1


def _schedule_deferred_delete(targets: List[Path], storage_root: Path, project_id: str) -> None:
    pending = [p for p in targets if p.exists()]
    if not pending:
        return

    def _retry_loop() -> None:
        nonlocal pending
        for delay in (0.4, 0.8, 1.5, 2.5, 4.0, 6.0):
            time.sleep(delay)
            still: List[Path] = []
            for p in pending:
                if not p.exists():
                    continue
                _delete_entry(p, storage_root)
                if p.exists():
                    still.append(p)
            pending = still
            if not pending:
                break

    threading.Thread(
        target=_retry_loop,
        name=f"vietdub-deferred-del-{project_id[:8]}",
        daemon=True,
    ).start()

_EXPORT_FILENAME_RE = re.compile(
    r"^(?P<stem>.+?)_(?:vietnamese|original|bilingual)(?:_(?:burn_in|soft))?(?:_\d+)?(?:_burnin)?\.(?:srt|ass|vtt|mp4|mkv|mov|avi|webm)$",
    re.IGNORECASE,
)


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except Exception:
        return False


def _leading_uuid(name: str) -> Optional[str]:
    if len(name) >= 36:
        cand = name[:36]
        if (len(name) == 36 or name[36] in {"_", "."}) and _is_uuid(cand):
            return cand
    return None


def _project_export_stems(project_name: str) -> Set[str]:
    stems: Set[str] = set()
    for fallback in ("vietdub", "vietdub_subtitles"):
        san = sanitize_filename(project_name, fallback=fallback)
        if san:
            stems.add(san)
            stem = Path(san).stem
            if stem:
                stems.add(stem)
    return {s for s in stems if s}


def _safe_unlink(path: Path, storage_root: Path) -> Tuple[int, int]:
    """Delete a single file strictly inside storage_root, retrying briefly on Windows file locks."""
    try:
        resolved = path.resolve()
        root_res = storage_root.resolve()
        if not resolved.is_relative_to(root_res) or not resolved.is_file():
            return 0, 0
    except Exception:
        return 0, 0

    try:
        size_bytes = int(resolved.stat().st_size)
    except Exception:
        size_bytes = 0

    for attempt in range(8):
        try:
            resolved.unlink(missing_ok=True)
            return 1, size_bytes
        except PermissionError:
            time.sleep(min(0.45, 0.08 * (attempt + 1)))
        except OSError:
            time.sleep(0.08)
    return 0, 0


def _safe_rmtree(path: Path, storage_root: Path) -> Tuple[int, int]:
    """Recursively remove a directory strictly inside storage_root."""
    try:
        resolved = path.resolve()
        root_res = storage_root.resolve()
        if resolved == root_res or not resolved.is_relative_to(root_res) or not resolved.is_dir():
            return 0, 0
    except Exception:
        return 0, 0

    file_count = 0
    total_bytes = 0
    try:
        for child in resolved.rglob("*"):
            if child.is_file():
                file_count += 1
                try:
                    total_bytes += int(child.stat().st_size)
                except Exception:
                    pass
    except Exception:
        pass

    for attempt in range(8):
        try:
            shutil.rmtree(resolved, ignore_errors=False)
            return file_count, total_bytes
        except FileNotFoundError:
            return file_count, total_bytes
        except PermissionError:
            time.sleep(min(0.45, 0.08 * (attempt + 1)))
        except OSError:
            time.sleep(0.08)

    shutil.rmtree(resolved, ignore_errors=True)
    remaining_files = sum(1 for c in resolved.rglob("*") if c.is_file()) if resolved.exists() else 0
    return max(0, file_count - remaining_files), total_bytes if remaining_files == 0 else 0


def _delete_entry(path: Path, storage_root: Path) -> Tuple[int, int]:
    if path.is_dir():
        return _safe_rmtree(path, storage_root)
    return _safe_unlink(path, storage_root)


def delete_project_media_files(
    media_rows: Iterable[MediaFile],
    settings: Optional[Settings] = None,
    keep_path: Optional[Path] = None,
) -> Tuple[int, int]:
    """Delete prior MediaFile artifacts inside storage when replacing a project's video."""
    cfg = settings or get_settings()
    storage_root = cfg.resolved_storage_dir.resolve()
    keep_resolved = keep_path.resolve() if keep_path is not None else None
    removed_files = 0
    freed_bytes = 0

    for mf in media_rows:
        for raw_p in (mf.stored_path, mf.extracted_audio_path):
            if not raw_p:
                continue
            cand = Path(raw_p)
            try:
                if keep_resolved is not None and cand.resolve() == keep_resolved:
                    continue
            except Exception:
                pass
            cnt, sz = _safe_unlink(cand, storage_root)
            removed_files += cnt
            freed_bytes += sz
    return removed_files, freed_bytes


def purge_project_permanently(
    db: Session,
    project_id: str,
    settings: Optional[Settings] = None,
) -> Dict[str, object]:
    """
    Permanently delete a project, its source/downloaded videos, audio extractions, chunks,
    subtitles, temp files, internal exports, logs, and all database records with zero backups.
    """
    cfg = settings or get_settings()
    storage_root = cfg.resolved_storage_dir.resolve()

    project = db.get(Project, project_id)
    if not project:
        return {"deleted": False, "project_id": project_id, "freed_bytes": 0, "removed_files_count": 0}

    deleted_stems = _project_export_stems(project.name)
    media_rows = db.scalars(select(MediaFile).where(MediaFile.project_id == project_id)).all()
    job_rows = db.scalars(select(Job).where(Job.project_id == project_id)).all()
    job_ids = [j.id for j in job_rows]
    chunk_rows = (
        db.scalars(select(JobChunk).where(JobChunk.job_id.in_(job_ids))).all()
        if job_ids
        else []
    )
    export_rows = db.scalars(select(ExportJob).where(ExportJob.project_id == project_id)).all()
    export_ids = [ej.id for ej in export_rows]

    # Abort any active video streams and running background workers first
    had_active_stream = mark_project_deleting(project_id)
    from app.pipeline.export_worker import export_job_manager
    from app.pipeline.worker import job_manager, ocr_preview_manager

    try:
        ocr_preview_manager.cancel_and_purge_project(project_id)
        job_manager.cancel_and_purge_jobs(job_ids)
        export_job_manager.cancel_and_purge_exports(export_ids)

        if had_active_stream:
            deadline = time.time() + 1.5
            while time.time() < deadline:
                with _DELETING_LOCK:
                    if _ACTIVE_STREAM_COUNT.get(project_id, 0) <= 0:
                        break
                time.sleep(0.05)
    except Exception:
        unmark_project_deleting(project_id)
        raise

    # Wrap file purge so deleting flag is always cleared even on unexpected errors
    try:
        tracked_files: List[Path] = []
        for mf in media_rows:
            if mf.stored_path:
                tracked_files.append(Path(mf.stored_path))
            if mf.extracted_audio_path:
                tracked_files.append(Path(mf.extracted_audio_path))
        for ch in chunk_rows:
            if ch.audio_path:
                tracked_files.append(Path(ch.audio_path))
        for ej in export_rows:
            if ej.output_path:
                tracked_files.append(Path(ej.output_path))

        # Wipe every DB row related to this project (no soft-delete, no history/logs kept)
        log_cond = ProcessingLog.project_id == project_id
        if job_ids:
            log_cond = (ProcessingLog.project_id == project_id) | (ProcessingLog.job_id.in_(job_ids))
        db.execute(delete(ProcessingLog).where(log_cond))
        db.execute(delete(ExportJob).where(ExportJob.project_id == project_id))
        db.execute(delete(SubtitleChangeHistory).where(SubtitleChangeHistory.project_id == project_id))
        db.execute(delete(SubtitleSuggestion).where(SubtitleSuggestion.project_id == project_id))
        db.execute(delete(SubtitleSegment).where(SubtitleSegment.project_id == project_id))
        db.execute(delete(SubtitleTrack).where(SubtitleTrack.project_id == project_id))
        if job_ids:
            db.execute(delete(JobChunk).where(JobChunk.job_id.in_(job_ids)))
        db.execute(delete(Job).where(Job.project_id == project_id))
        db.execute(delete(MediaFile).where(MediaFile.project_id == project_id))
        db.execute(delete(TranslationGlossary).where(TranslationGlossary.project_id == project_id))
        # Clean project dubbing records and project-scoped cloned voices safely
        dp_ids = list(db.scalars(select(DubbingProject.id).where(DubbingProject.project_id == project_id)).all())
        db.execute(delete(DubbingJob).where(DubbingJob.project_id == project_id))
        if dp_ids:
            db.execute(delete(DubbingSegment).where(DubbingSegment.dubbing_project_id.in_(dp_ids)))
            db.execute(delete(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id.in_(dp_ids)))
            db.execute(delete(DubbingProject).where(DubbingProject.id.in_(dp_ids)))
        db.execute(delete(TTSVoice).where(TTSVoice.project_id == project_id))
        db.delete(project)
        db.flush()

        # Check active stems AFTER deleting this project so shared project names are respected
        remaining_names = db.scalars(select(Project.name)).all()
        active_stems: Set[str] = set()
        for rname in remaining_names:
            active_stems.update(_project_export_stems(rname))
        unused_stems = deleted_stems - active_stems

        removed_files = 0
        freed_bytes = 0
        seen_resolved: Set[str] = set()
        attempted_targets: List[Path] = []

        def _track_delete(target: Path) -> None:
            nonlocal removed_files, freed_bytes
            try:
                key = str(target.resolve())
            except Exception:
                key = str(target)
            if key in seen_resolved:
                return
            seen_resolved.add(key)
            attempted_targets.append(target)
            cnt, sz = _delete_entry(target, storage_root)
            removed_files += cnt
            freed_bytes += sz

        for p in tracked_files:
            _track_delete(p)

        # Project media folder (uploads/URL downloads/extracted artifacts inside media/{project_id})
        proj_media_dir = cfg.media_dir / project_id
        if proj_media_dir.exists():
            _track_delete(proj_media_dir)

        proj_dubbing_dir = cfg.dubbing_dir / project_id
        if proj_dubbing_dir.exists():
            _track_delete(proj_dubbing_dir)

        # Job chunk folders (chunks/{job_id})
        for jid in job_ids:
            cdir = cfg.chunks_dir / jid
            if cdir.exists():
                _track_delete(cdir)
        if cfg.chunks_dir.is_dir():
            for entry in cfg.chunks_dir.iterdir():
                if project_id in entry.name:
                    _track_delete(entry)

        # Extracted audio & subtitle files keyed by project_id
        for folder in (cfg.audio_dir, cfg.subtitles_dir, cfg.uploads_dir):
            if folder.is_dir():
                for entry in folder.iterdir():
                    if entry.name.startswith(project_id):
                        _track_delete(entry)

        # Temporary working files keyed by project_id, export_job_id, or dubbing_project_id
        if cfg.temp_dir.is_dir():
            export_prefixes = tuple(f"export_{eid}" for eid in export_ids)
            dub_prefixes = tuple(f"{pfx}{dpid}" for dpid in dp_ids for pfx in ("dub_", "prosody_"))
            for entry in cfg.temp_dir.iterdir():
                if (
                    (project_id in entry.name)
                    or (export_prefixes and entry.name.startswith(export_prefixes))
                    or (dub_prefixes and entry.name.startswith(dub_prefixes))
                ):
                    _track_delete(entry)

        # Subtitle/video exports saved directly under storage/exports for this project
        if cfg.exports_dir.is_dir() and unused_stems:
            for entry in cfg.exports_dir.iterdir():
                if not entry.is_file():
                    continue
                m = _EXPORT_FILENAME_RE.match(entry.name)
                if m and m.group("stem") in unused_stems:
                    _track_delete(entry)

        # Sweep any stale leftovers from prior runs so disk state always matches active projects
        orphan_sweep = purge_orphaned_project_storage(db, settings=cfg)
        removed_files += int(orphan_sweep.get("removed_files_count", 0))
        freed_bytes += int(orphan_sweep.get("freed_bytes", 0))

        # If Windows temporarily kept a browser stream file locked, keep retrying cleanly in background
        still_exists = [t for t in attempted_targets if t.exists()]
        if still_exists:
            _schedule_deferred_delete(still_exists, storage_root, project_id)

        try:
            db.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
        except Exception:
            pass

        finally_msg = (
            f"[DELETE] Đã xóa vĩnh viễn dự án {project_id} ({removed_files} files, giải phóng {freed_bytes / (1024 * 1024):.2f} MB)."
        )
        logger.info(finally_msg)
        return {
            "deleted": True,
            "project_id": project_id,
            "removed_files_count": removed_files,
            "freed_bytes": freed_bytes,
        }
    finally:
        unmark_project_deleting(project_id)


def purge_orphaned_project_storage(
    db: Session,
    settings: Optional[Settings] = None,
    min_age_seconds: float = 0.0,
) -> Dict[str, int]:
    """
    Sweep orphaned project/job/export storage artifacts and DB rows left over from past crashes
    or legacy deletions without touching any currently active project.
    """
    cfg = settings or get_settings()
    storage_root = cfg.resolved_storage_dir.resolve()

    active_projects = db.execute(select(Project.id, Project.name)).all()
    active_project_ids: Set[str] = {str(pid) for pid, _ in active_projects}
    active_stems: Set[str] = set()
    for _, pname in active_projects:
        active_stems.update(_project_export_stems(pname))

    active_job_ids: Set[str] = {str(jid) for jid in db.scalars(select(Job.id)).all()}
    active_dp_ids: Set[str] = {
        str(dpid)
        for dpid in db.scalars(
            select(DubbingProject.id).where(DubbingProject.project_id.in_(active_project_ids))
            if active_project_ids
            else select(DubbingProject.id).where(DubbingProject.id == "")
        ).all()
    }
    active_export_rows = db.execute(select(ExportJob.id, ExportJob.output_path)).all()
    active_export_ids: Set[str] = {str(eid) for eid, _ in active_export_rows}
    active_export_paths: Set[str] = set()
    for _, opath in active_export_rows:
        if opath:
            try:
                active_export_paths.add(str(Path(opath).resolve()))
            except Exception:
                pass

    # Clean orphaned DB rows referencing deleted projects/jobs
    orphan_db_rows = 0
    for model_cls, col in (
        (MediaFile, MediaFile.project_id),
        (Job, Job.project_id),
        (SubtitleTrack, SubtitleTrack.project_id),
        (SubtitleSegment, SubtitleSegment.project_id),
        (SubtitleSuggestion, SubtitleSuggestion.project_id),
        (SubtitleChangeHistory, SubtitleChangeHistory.project_id),
        (TranslationGlossary, TranslationGlossary.project_id),
        (ExportJob, ExportJob.project_id),
        (DubbingJob, DubbingJob.project_id),
        (DubbingProject, DubbingProject.project_id),
    ):
        stmt = delete(model_cls)
        if active_project_ids:
            stmt = stmt.where(~col.in_(active_project_ids))
        res = db.execute(stmt)
        orphan_db_rows += int(res.rowcount or 0)

    if active_job_ids:
        res = db.execute(delete(JobChunk).where(~JobChunk.job_id.in_(active_job_ids)))
    else:
        res = db.execute(delete(JobChunk))
    orphan_db_rows += int(res.rowcount or 0)

    log_stmt = delete(ProcessingLog).where(ProcessingLog.project_id.is_not(None))
    if active_project_ids:
        log_stmt = log_stmt.where(~ProcessingLog.project_id.in_(active_project_ids))
    res = db.execute(log_stmt)
    orphan_db_rows += int(res.rowcount or 0)

    removed_files = 0
    freed_bytes = 0
    cutoff_ts = time.time() - max(0.0, float(min_age_seconds))

    def _wipe(target: Path) -> None:
        nonlocal removed_files, freed_bytes
        if min_age_seconds > 0.0:
            try:
                if target.stat().st_mtime > cutoff_ts:
                    return
            except Exception:
                pass
        cnt, sz = _delete_entry(target, storage_root)
        removed_files += cnt
        freed_bytes += sz

    # UUID-named media & dubbing folders belonging to deleted projects
    for proj_parent in (cfg.media_dir, cfg.dubbing_dir):
        if proj_parent.is_dir():
            for entry in proj_parent.iterdir():
                lead = _leading_uuid(entry.name)
                if lead and lead not in active_project_ids:
                    _wipe(entry)

    # UUID-named chunk folders belonging to deleted jobs
    if cfg.chunks_dir.is_dir():
        for entry in cfg.chunks_dir.iterdir():
            lead = _leading_uuid(entry.name)
            if lead and lead not in active_job_ids:
                _wipe(entry)

    # Project-prefixed files in audio/subtitles/uploads
    for folder in (cfg.audio_dir, cfg.subtitles_dir, cfg.uploads_dir):
        if folder.is_dir():
            for entry in folder.iterdir():
                lead = _leading_uuid(entry.name)
                if lead and lead not in active_project_ids:
                    _wipe(entry)

    # Temp export & dubbing files belonging to deleted export jobs / dubbing projects / projects
    if cfg.temp_dir.is_dir():
        for entry in cfg.temp_dir.iterdir():
            if entry.name.startswith("export_"):
                rest = entry.name[len("export_") :]
                lead = _leading_uuid(rest)
                if lead and lead not in active_export_ids:
                    _wipe(entry)
            elif entry.name.startswith(("dub_", "prosody_")):
                rest = entry.name.split("_", 1)[1] if "_" in entry.name else ""
                lead = _leading_uuid(rest)
                if lead and lead not in active_dp_ids:
                    _wipe(entry)
            else:
                lead = _leading_uuid(entry.name)
                if lead and lead not in active_project_ids:
                    _wipe(entry)

    # Orphaned generated exports whose project & ExportJob no longer exist
    if cfg.exports_dir.is_dir():
        for entry in cfg.exports_dir.iterdir():
            if not entry.is_file():
                continue
            try:
                if str(entry.resolve()) in active_export_paths:
                    continue
            except Exception:
                pass
            m = _EXPORT_FILENAME_RE.match(entry.name)
            if m and m.group("stem") not in active_stems:
                _wipe(entry)

    if orphan_db_rows > 0 or removed_files > 0:
        try:
            db.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
        except Exception:
            pass
        logger.info(
            "[CLEANUP] Dọn rác lưu trữ dự án cũ: %d DB rows, %d files (%.2f MB).",
            orphan_db_rows,
            removed_files,
            freed_bytes / (1024 * 1024),
        )

    return {
        "orphan_db_rows": orphan_db_rows,
        "removed_files_count": removed_files,
        "freed_bytes": freed_bytes,
    }
