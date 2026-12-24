from __future__ import annotations

import json
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import session_scope
from app.media.ffmpeg import (
    MediaProcessingError,
    detect_silences,
    extract_audio,
    extract_subtitle_track,
    probe_media,
    split_audio_chunk,
)
from app.media.ocr import (
    OcrExtractionReport,
    OcrProcessingError,
    _text_similarity,
    compute_missing_intervals,
    extract_burned_in_subtitles_ocr,
    extract_burned_in_subtitles_ocr_with_report,
)
from app.media.subtitle_io import SubtitleCue, is_vietnamese_text_sample, is_vietnamese_track, parse_subtitle_file
from app.models import (
    Job,
    JobChunk,
    MediaFile,
    Project,
    SubtitleSegment,
    SubtitleSuggestion,
    SubtitleTrack,
    TranslationGlossary,
)
from app.pipeline.chunker import plan_audio_chunks
from app.pipeline.context_manager import build_translation_context
from app.pipeline.events import job_event_bus
from app.pipeline.merger import MergedSegment, merge_chunk_transcripts
from app.pipeline.smart_fix import SubtitleLimits, extend_segment_timings_for_cps
from app.pipeline.text_filters import CREDIT_SKIP_REASON, is_credit_or_metadata_line
from app.pipeline.validator import validate_segments
from app.providers.gemini_provider import normalize_issue_type
from app.services.review_service import (
    _capture_track_snapshot,
    record_change_history,
    scan_track_for_smart_length_suggestions,
)
from app.providers.base import (
    ProviderError,
    QualityReviewProvider,
    ReviewSegmentItem,
    TranscriptionProvider,
    TranslationProvider,
    TranslationSegmentRequest,
)
from app.providers.registry import (
    get_gemini_review_provider,
    get_transcription_provider,
    get_translation_provider,
)
from app.security.secrets import redact_secrets
from app.services.log_service import add_processing_log
from app.services.settings_service import get_app_config, get_provider_config

ACTIVE_JOB_STATES = {
    "PENDING",
    "PROBING",
    "EXTRACTING",
    "TRANSCRIBING",
    "TRANSLATING",
    "REVIEWING",
    "VALIDATING",
    "EXPORTING",
}


_ORIGINAL_OCR_FN = extract_burned_in_subtitles_ocr


class _OcrConcurrencyLimiter:
    """Bounds simultaneous heavy RapidOCR/OpenCV tasks across preview & pipeline jobs."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self.active_count = 0

    def acquire(self, cancel_check: Callable[[], bool]) -> bool:
        with self._cv:
            while True:
                if cancel_check():
                    return False
                with session_scope() as db:
                    max_ocr = max(1, min(2, int(get_app_config(db).get("max_concurrent_ocr_jobs") or 1)))
                if self.active_count < max_ocr:
                    self.active_count += 1
                    return True
                self._cv.wait(timeout=0.35)

    def release(self) -> None:
        with self._cv:
            self.active_count = max(0, self.active_count - 1)
            self._cv.notify_all()


_ocr_limiter = _OcrConcurrencyLimiter()


class JobCancelledException(RuntimeError):
    """Raised internally when a job is cancelled by the user."""


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slot_cv = threading.Condition()
        self._active_workers = 0
        self._shutting_down = False
        self._cancel_events: Dict[str, threading.Event] = {}
        self._stop_reasons: Dict[str, str] = {}
        self._running_jobs: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="vietdub-job")
        # Optional provider factory overrides for automated tests
        self.transcription_factory: Optional[Callable[[Any], TranscriptionProvider]] = None
        self.translation_factory: Optional[Callable[[Any], TranslationProvider]] = None
        self.gemini_review_factory: Optional[Callable[[Any], QualityReviewProvider]] = None

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._running_jobs

    def recover_interrupted_jobs(self) -> None:
        with session_scope() as db:
            jobs = db.scalars(select(Job).where(Job.state.in_(ACTIVE_JOB_STATES))).all()
            for job in jobs:
                job.state = "PAUSED"
                job.error_message = None
                job.current_step_message = "Đã tạm dừng khi ứng dụng đóng — nhấn 'Tiếp tục (Resume)' để chạy tiếp từ checkpoint."
                proj = db.get(Project, job.project_id)
                if proj and proj.status == "processing":
                    proj.status = "paused"
            # Recover any media left in "extracting" state after abrupt restart so user can resume
            all_media = db.scalars(select(MediaFile)).all()
            for mf in all_media:
                try:
                    op = json.loads(mf.ocr_probe_json or "{}")
                except Exception:
                    op = {}
                if isinstance(op, dict) and op.get("ocr_status") == "extracting":
                    op["ocr_status"] = "paused"
                    op["status_message"] = "Tạm dừng do khởi động lại máy chủ — có thể nhấn Tiếp tục (Resume)."
                    mf.ocr_probe_json = json.dumps(op, ensure_ascii=False)

    def _get_cancel_event(self, job_id: str) -> threading.Event:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is None:
                ev = threading.Event()
                self._cancel_events[job_id] = ev
            return ev

    def _check_cancelled(self, job_id: str) -> None:
        ev = self._get_cancel_event(job_id)
        if ev.is_set():
            raise JobCancelledException("Job đã bị hủy bởi người dùng.")

    def _pace_between_requests(self, job_id: str, min_s: float = 3.0, max_s: float = 5.0) -> None:
        # Pause briefly between consecutive API chunks/batches to avoid Free Tier RPM/TPM spikes.
        ev = self._get_cancel_event(job_id)
        if ev.wait(timeout=random.uniform(min_s, max_s)):
            raise JobCancelledException("Job đã bị hủy bởi người dùng.")

    def start_or_resume_job(
        self,
        job_id: str,
        *,
        retry_failed_only: bool = False,
        extra_options: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            if self._shutting_down:
                logging.getLogger(__name__).warning("JobManager is shutting down; ignoring start for job %s.", job_id)
                return
            if job_id in self._running_jobs:
                return
            self._running_jobs.add(job_id)
            self._stop_reasons.pop(job_id, None)
            ev = self._cancel_events.get(job_id)
            if ev is None:
                self._cancel_events[job_id] = threading.Event()
            else:
                ev.clear()

        self._executor.submit(self._run_job_safe, job_id, retry_failed_only, extra_options or {})

    def ensure_ready(self) -> None:
        """Re-open the executor if lifespan restarts within the same Python process."""
        with self._lock:
            if self._shutting_down:
                self._shutting_down = False
                self._executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="vietdub-job")

    def shutdown(self, timeout_sec: float = 5.0) -> bool:
        """Stop accepting new jobs, signal active jobs to pause, wait up to timeout, and shut down executor."""
        log = logging.getLogger(__name__)
        with self._lock:
            self._shutting_down = True
            active_ids = list(self._running_jobs)
            for jid in active_ids:
                self._stop_reasons[jid] = "paused"
                ev = self._cancel_events.get(jid)
                if ev is None:
                    ev = threading.Event()
                    self._cancel_events[jid] = ev
                ev.set()
        with self._slot_cv:
            self._slot_cv.notify_all()

        deadline = time.monotonic() + max(0.0, timeout_sec)
        while time.monotonic() < deadline:
            with self._lock:
                if not self._running_jobs:
                    break
            time.sleep(0.05)

        with self._lock:
            still_running = list(self._running_jobs)

        drained = len(still_running) == 0
        if not drained:
            log.warning("JobManager shutdown timed out with %d job(s) still active: %s", len(still_running), still_running)
        try:
            self._executor.shutdown(wait=drained, cancel_futures=True)
        except Exception as exc:
            log.warning("JobManager executor shutdown warning: %s", exc)
        return drained

    def pause_job(self, job_id: str) -> bool:
        with self._lock:
            self._stop_reasons[job_id] = "paused"
            worker_active = job_id in self._running_jobs
        ev = self._get_cancel_event(job_id)
        ev.set()
        proj_id_to_stop: Optional[str] = None
        with session_scope() as db:
            job = db.get(Job, job_id)
            if not job:
                return False
            proj_id_to_stop = job.project_id
            self._freeze_running_stage_timings(job, "paused")
            try:
                cp = json.loads(job.checkpoint_data_json or "{}")
                if not isinstance(cp, dict):
                    cp = {}
            except Exception:
                cp = {}
            cp["worker_winding_down"] = bool(worker_active)
            job.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)
            if job.state in ACTIVE_JOB_STATES or job.state == "PAUSED":
                job.state = "PAUSED"
                job.current_step_message = (
                    "Đã tạm dừng — đang hoàn tất chốt bước hiện tại..."
                    if worker_active
                    else "Đã tạm dừng — tiến trình & phụ đề đã được lưu, nhấn Tiếp tục để chạy tiếp."
                )
                proj = db.get(Project, job.project_id)
                if proj:
                    proj.status = "paused"
            if not worker_active and proj_id_to_stop:
                mf = db.scalar(select(MediaFile).where(MediaFile.project_id == proj_id_to_stop))
                if mf and mf.ocr_probe_json:
                    try:
                        op = json.loads(mf.ocr_probe_json)
                        if isinstance(op, dict) and op.get("ocr_status") == "extracting":
                            op["ocr_status"] = "paused"
                            op["status_message"] = "Đã tạm dừng — nhấn Tiếp tục (Resume) để quét tiếp."
                            mf.ocr_probe_json = json.dumps(op, ensure_ascii=False)
                    except Exception:
                        pass
        if proj_id_to_stop:
            ocr_preview_manager.cancel_extraction(proj_id_to_stop, reason="paused")
        self._emit_job_snapshot(job_id, "job_paused")
        return True

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            self._stop_reasons[job_id] = "cancelled"
        ev = self._get_cancel_event(job_id)
        ev.set()
        proj_id_to_stop: Optional[str] = None
        with session_scope() as db:
            job = db.get(Job, job_id)
            if not job:
                return False
            proj_id_to_stop = job.project_id
            if job.state in ACTIVE_JOB_STATES:
                job.state = "CANCELLED"
                job.current_step_message = "Đã hủy theo yêu cầu người dùng"
                job.finished_at = datetime.now(timezone.utc)
                proj = db.get(Project, job.project_id)
                if proj:
                    proj.status = "cancelled"
        if proj_id_to_stop:
            ocr_preview_manager.cancel_extraction(proj_id_to_stop, reason="cancelled")
        self._emit_job_snapshot(job_id, "job_cancelled")
        return True

    def cancel_and_purge_jobs(self, job_ids: List[str], timeout_sec: float = 2.0) -> None:
        """Stop any running jobs for a deleted project and drop in-memory cancel state."""
        targets = [jid for jid in job_ids if jid]
        if not targets:
            return
        with self._lock:
            for jid in targets:
                self._stop_reasons[jid] = "cancelled"
                ev = self._cancel_events.get(jid)
                if ev is None:
                    ev = threading.Event()
                    self._cancel_events[jid] = ev
                ev.set()

        deadline = time.time() + max(0.0, timeout_sec)
        while time.time() < deadline:
            with self._lock:
                still_running = any(jid in self._running_jobs for jid in targets)
            if not still_running:
                break
            time.sleep(0.05)

        with self._lock:
            for jid in targets:
                if jid not in self._running_jobs:
                    self._cancel_events.pop(jid, None)
                    self._stop_reasons.pop(jid, None)

    def _update_job(
        self,
        job_id: str,
        *,
        state: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        error_message: Optional[str] = None,
        clear_error: bool = False,
        checkpoint_updates: Optional[Dict[str, Any]] = None,
        detected_language: Optional[str] = None,
        total_chunks: Optional[int] = None,
        completed_chunks: Optional[int] = None,
        failed_chunks: Optional[int] = None,
        finished: bool = False,
    ) -> None:
        with session_scope() as db:
            job = db.get(Job, job_id)
            if not job:
                return
            if state is not None:
                job.state = state
            if progress is not None:
                job.progress_percent = round(min(100.0, max(0.0, progress)), 1)
            if message is not None:
                job.current_step_message = message
            if clear_error or state == "COMPLETED":
                job.error_message = None
            elif error_message is not None:
                job.error_message = redact_secrets(error_message)
            if detected_language is not None:
                job.detected_language = detected_language
            if total_chunks is not None:
                job.total_chunks = total_chunks
            if completed_chunks is not None:
                job.completed_chunks = completed_chunks
            if failed_chunks is not None:
                job.failed_chunks = failed_chunks
            if checkpoint_updates:
                try:
                    cp = json.loads(job.checkpoint_data_json or "{}")
                except Exception:
                    cp = {}
                cp.update(checkpoint_updates)
                job.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)
            if finished:
                job.finished_at = datetime.now(timezone.utc)
        self._emit_job_snapshot(job_id, "job_progress")

    def _stage_begin(self, job_id: str, stage_key: str, label: str) -> tuple[float, float]:
        t0 = time.monotonic()
        now_iso = datetime.now(timezone.utc).isoformat()
        prev_elapsed = 0.0
        with session_scope() as db:
            job = db.get(Job, job_id)
            if not job:
                return t0, 0.0
            try:
                cp = json.loads(job.checkpoint_data_json or "{}")
                if not isinstance(cp, dict):
                    cp = {}
            except Exception:
                cp = {}
            timings = dict(cp.get("stage_timings") or {})
            prev = timings.get(stage_key)
            if isinstance(prev, dict):
                prev_elapsed = max(0.0, float(prev.get("elapsed_seconds") or 0.0))
            timings[stage_key] = {
                "label": label,
                "status": "running",
                "started_at": now_iso,
                "finished_at": None,
                "base_elapsed_seconds": round(prev_elapsed, 2),
                "elapsed_seconds": round(prev_elapsed, 2),
            }
            cp["stage_timings"] = timings
            job.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)
        self._emit_job_snapshot(job_id, "job_progress")
        return t0, prev_elapsed

    def _stage_end(
        self,
        job_id: str,
        stage_key: str,
        t0: float,
        prev_elapsed: float = 0.0,
        *,
        label: Optional[str] = None,
        status: str = "completed",
        elapsed_override: Optional[float] = None,
    ) -> float:
        elapsed = (
            max(0.0, float(elapsed_override))
            if elapsed_override is not None
            else (prev_elapsed + max(0.0, time.monotonic() - t0))
        )
        elapsed_r = round(elapsed, 2)
        now_iso = datetime.now(timezone.utc).isoformat()
        with session_scope() as db:
            job = db.get(Job, job_id)
            if not job:
                return elapsed_r
            try:
                cp = json.loads(job.checkpoint_data_json or "{}")
                if not isinstance(cp, dict):
                    cp = {}
            except Exception:
                cp = {}
            timings = dict(cp.get("stage_timings") or {})
            prev = dict(timings.get(stage_key) or {}) if isinstance(timings.get(stage_key), dict) else {}
            timings[stage_key] = {
                "label": label or prev.get("label") or stage_key,
                "status": status,
                "started_at": prev.get("started_at") or now_iso,
                "finished_at": now_iso,
                "base_elapsed_seconds": elapsed_r,
                "elapsed_seconds": elapsed_r,
            }
            cp["stage_timings"] = timings
            job.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)
        self._emit_job_snapshot(job_id, "job_progress")
        return elapsed_r

    def _record_chunk_timing(self, job_id: str, chunk_idx: int, elapsed_seconds: float) -> None:
        with session_scope() as db:
            job = db.get(Job, job_id)
            if not job:
                return
            try:
                cp = json.loads(job.checkpoint_data_json or "{}")
                if not isinstance(cp, dict):
                    cp = {}
            except Exception:
                cp = {}
            ct = dict(cp.get("chunk_timings") or {})
            ct[str(chunk_idx)] = round(max(0.0, float(elapsed_seconds)), 2)
            cp["chunk_timings"] = ct
            job.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)

    @staticmethod
    def _freeze_running_stage_timings(job: Job, target_status: str = "paused") -> None:
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        try:
            cp = json.loads(job.checkpoint_data_json or "{}")
            if not isinstance(cp, dict):
                cp = {}
        except Exception:
            cp = {}
        timings = cp.get("stage_timings")
        if not isinstance(timings, dict):
            return
        changed = False
        for key, entry in timings.items():
            if not isinstance(entry, dict) or entry.get("status") != "running":
                continue
            base_el = max(0.0, float(entry.get("base_elapsed_seconds") or 0.0))
            st_raw = entry.get("started_at")
            delta = 0.0
            if isinstance(st_raw, str) and st_raw:
                try:
                    st_dt = datetime.fromisoformat(st_raw.replace("Z", "+00:00"))
                    if st_dt.tzinfo is None:
                        st_dt = st_dt.replace(tzinfo=timezone.utc)
                    delta = max(0.0, (now - st_dt).total_seconds())
                except Exception:
                    delta = 0.0
            total_el = round(base_el + delta, 2)
            entry["status"] = target_status
            entry["base_elapsed_seconds"] = total_el
            entry["elapsed_seconds"] = total_el
            entry["finished_at"] = now_iso
            timings[key] = entry
            changed = True
        if changed:
            cp["stage_timings"] = timings
            job.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)

    def _emit_job_snapshot(self, job_id: str, event_type: str) -> None:
        with session_scope() as db:
            job = db.get(Job, job_id)
            if not job:
                return
            try:
                cp = json.loads(job.checkpoint_data_json or "{}")
                if not isinstance(cp, dict):
                    cp = {}
            except Exception:
                cp = {}
            payload = {
                "job_id": job.id,
                "project_id": job.project_id,
                "state": job.state,
                "progress_percent": job.progress_percent,
                "current_step_message": job.current_step_message,
                "total_chunks": job.total_chunks,
                "completed_chunks": job.completed_chunks,
                "failed_chunks": job.failed_chunks,
                "error_message": job.error_message,
                "checkpoint_data": cp,
                "started_at": (
                    job.started_at.replace(tzinfo=timezone.utc).isoformat()
                    if job.started_at and job.started_at.tzinfo is None
                    else (job.started_at.isoformat() if job.started_at else None)
                ),
                "finished_at": (
                    job.finished_at.replace(tzinfo=timezone.utc).isoformat()
                    if job.finished_at and job.finished_at.tzinfo is None
                    else (job.finished_at.isoformat() if job.finished_at else None)
                ),
            }
        job_event_bus.publish(job_id, event_type, payload)

    def _run_job_safe(self, job_id: str, retry_failed_only: bool, extra_options: Dict[str, Any]) -> None:
        acquired = False
        terminal_event: Optional[str] = None
        try:
            with self._slot_cv:
                while True:
                    if self._get_cancel_event(job_id).is_set():
                        raise JobCancelledException("Job đã bị hủy khi chờ trong hàng đợi.")
                    with session_scope() as db:
                        max_parallel = max(1, min(3, int(get_app_config(db).get("max_concurrent_jobs") or 1)))
                    if self._active_workers < max_parallel:
                        self._active_workers += 1
                        acquired = True
                        break
                    self._slot_cv.wait(timeout=0.4)

            self._run_job(job_id, retry_failed_only=retry_failed_only, extra_options=extra_options)
        except JobCancelledException:
            with self._lock:
                reason = self._stop_reasons.pop(job_id, "cancelled")
            with session_scope() as db:
                job = db.get(Job, job_id)
                if job:
                    self._freeze_running_stage_timings(job, "paused" if reason == "paused" else "cancelled")
                    try:
                        cp = json.loads(job.checkpoint_data_json or "{}")
                        if not isinstance(cp, dict):
                            cp = {}
                    except Exception:
                        cp = {}
                    cp["worker_winding_down"] = False
                    job.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)
                    if reason == "paused":
                        job.state = "PAUSED"
                        job.current_step_message = "Đã tạm dừng — tiến trình & phụ đề đã được lưu, nhấn Tiếp tục để chạy tiếp."
                        proj = db.get(Project, job.project_id)
                        if proj:
                            proj.status = "paused"
                        mf = db.scalar(select(MediaFile).where(MediaFile.project_id == job.project_id))
                        if mf and mf.ocr_probe_json:
                            try:
                                op = json.loads(mf.ocr_probe_json)
                                if isinstance(op, dict) and op.get("ocr_status") == "extracting":
                                    op["ocr_status"] = "paused"
                                    op["status_message"] = "Đã tạm dừng — nhấn Tiếp tục (Resume) để quét tiếp."
                                    mf.ocr_probe_json = json.dumps(op, ensure_ascii=False)
                            except Exception:
                                pass
                        add_processing_log("PAUSED", "Tác vụ xử lý đã tạm dừng và lưu checkpoint.", "INFO", job.project_id, job_id)
                    else:
                        job.state = "CANCELLED"
                        job.current_step_message = "Đã hủy tác vụ"
                        job.finished_at = datetime.now(timezone.utc)
                        proj = db.get(Project, job.project_id)
                        if proj:
                            proj.status = "cancelled"
                        add_processing_log("CANCELLED", "Tác vụ xử lý đã bị hủy.", "WARNING", job.project_id, job_id)
            terminal_event = "job_paused" if reason == "paused" else "job_cancelled"
        except Exception as exc:
            err_msg = redact_secrets(str(exc))
            with session_scope() as db:
                job = db.get(Job, job_id)
                if job:
                    self._freeze_running_stage_timings(job, "failed")
                    try:
                        cp = json.loads(job.checkpoint_data_json or "{}")
                        if not isinstance(cp, dict):
                            cp = {}
                    except Exception:
                        cp = {}
                    cp["worker_winding_down"] = False
                    job.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)
                    job.state = "FAILED"
                    job.error_message = err_msg
                    job.current_step_message = f"Lỗi: {err_msg[:200]}"
                    job.finished_at = datetime.now(timezone.utc)
                    proj = db.get(Project, job.project_id)
                    if proj:
                        proj.status = "failed"
                    add_processing_log("FAILED", err_msg, "ERROR", job.project_id, job_id)
            terminal_event = "job_failed"
        finally:
            if acquired:
                with self._slot_cv:
                    self._active_workers = max(0, self._active_workers - 1)
                    self._slot_cv.notify_all()
            with self._lock:
                self._running_jobs.discard(job_id)
        if terminal_event:
            self._emit_job_snapshot(job_id, terminal_event)

    def _run_job(self, job_id: str, retry_failed_only: bool, extra_options: Dict[str, Any]) -> None:
        settings = get_settings()
        settings.ensure_storage_dirs()

        with session_scope() as db:
            job = db.get(Job, job_id)
            if not job:
                return
            project = db.get(Project, job.project_id)
            if not project:
                raise RuntimeError("Không tìm thấy dự án.")
            try:
                checkpoint = json.loads(job.checkpoint_data_json or "{}")
            except Exception:
                checkpoint = {}

            media = db.scalar(select(MediaFile).where(MediaFile.project_id == project.id))
            if not media and not (checkpoint.get("probed") and checkpoint.get("source_ready")):
                raise RuntimeError("Dự án chưa có video đầu vào.")

            project.status = "processing"
            job.error_message = None
            if not job.started_at:
                job.started_at = datetime.now(timezone.utc)

            # Persist extra options in checkpoint and clear winding-down flag
            checkpoint["worker_winding_down"] = False
            if extra_options:
                checkpoint["options"] = {**checkpoint.get("options", {}), **extra_options}
            job.checkpoint_data_json = json.dumps(checkpoint, ensure_ascii=False)
            options = checkpoint.get("options", {})

            project_id = project.id
            video_path = Path(media.stored_path) if media else None
            subtitle_mode = job.subtitle_mode
            provider_mode = job.provider_mode
            translation_style = job.translation_style
            source_language = job.source_language
            target_language = job.target_language
            selected_audio_stream = job.selected_audio_stream
            selected_subtitle_stream = job.selected_subtitle_stream
            chunk_duration = job.chunk_duration_seconds
            overlap_seconds = job.overlap_seconds
            app_cfg = get_app_config(db)
            prov_cfg = get_provider_config(db)

        self._check_cancelled(job_id)

        # Stage 1: PROBING
        if not checkpoint.get("probed"):
            t_probe, p_probe = self._stage_begin(job_id, "probing", "Phân tích video")
            self._update_job(job_id, state="PROBING", progress=5.0, message="Đang phân tích cấu trúc video và nguồn phụ đề...")
            add_processing_log("PROBING", f"Bắt đầu kiểm tra media: {video_path.name}", "INFO", project_id, job_id)
            with session_scope() as db:
                existing_media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
                already_probed = bool(existing_media and existing_media.duration_seconds > 0 and existing_media.detected_case)
            probe = probe_media(
                video_path,
                verify_subtitle_content=True,
                detect_burned_in=not already_probed,
                roi_bottom_ratio=float(app_cfg.get("ocr_roi_bottom_ratio") or 0.28),
            )
            with session_scope() as db:
                m = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
                if m:
                    m.duration_seconds = probe.duration_seconds
                    m.width = probe.width
                    m.height = probe.height
                    m.fps = probe.fps
                    m.video_codec = probe.video_codec
                    m.audio_tracks_json = json.dumps([t.__dict__ for t in probe.audio_tracks], ensure_ascii=False)
                    m.subtitle_tracks_json = json.dumps([t.__dict__ for t in probe.subtitle_tracks], ensure_ascii=False)
                    m.has_audio = probe.has_audio
                    m.has_embedded_subtitles = probe.has_embedded_subtitles
                    m.has_burned_in_subtitles = bool(probe.has_burned_in_subtitles or m.has_burned_in_subtitles)
                    try:
                        prev_probe = json.loads(m.ocr_probe_json or "{}")
                        if not isinstance(prev_probe, dict):
                            prev_probe = {}
                    except Exception:
                        prev_probe = {}
                    if probe.burned_in_sample_texts:
                        prev_probe["sample_texts"] = probe.burned_in_sample_texts
                    if probe.burned_in_avg_confidence > 0:
                        prev_probe["avg_confidence"] = probe.burned_in_avg_confidence
                    if probe.burned_in_confidence_level != "none":
                        prev_probe["confidence_level"] = probe.burned_in_confidence_level
                    if m.has_burned_in_subtitles and prev_probe.get("ocr_status") not in {"extracted", "extracting"}:
                        prev_probe["ocr_status"] = "detected"
                    m.ocr_probe_json = json.dumps(prev_probe, ensure_ascii=False)
                    if m.has_burned_in_subtitles and not probe.has_valid_subtitle_track:
                        m.detected_case = "CASE_C_BURNED_IN_OCR"
                    else:
                        m.detected_case = probe.detected_case
            checkpoint["probed"] = True
            self._update_job(job_id, checkpoint_updates={"probed": True})
            self._stage_end(job_id, "probing", t_probe, p_probe, label="Phân tích video")

        extracted_has_vietnamese = bool(checkpoint.get("extracted_has_vietnamese", False))
        if not checkpoint.get("source_ready"):
            with session_scope() as db:
                media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
                assert media is not None
                detected_case = media.detected_case
                has_audio = media.has_audio
                has_burned_in = media.has_burned_in_subtitles
                duration_seconds = media.duration_seconds
                audio_tracks = json.loads(media.audio_tracks_json or "[]")
                subtitle_tracks = json.loads(media.subtitle_tracks_json or "[]")
                extracted_audio_path = Path(media.extracted_audio_path) if media.extracted_audio_path else None

            self._check_cancelled(job_id)

            # Determine effective pipeline mode strictly in priority order A -> B -> C:
            # A. Valid embedded subtitle track -> extract_track
            # B. Burned-in subtitles detected on video frames -> ocr_burned_in
            # C. Audio dialogue without subtitles -> transcribe_audio (ASR)
            effective_mode = subtitle_mode
            if effective_mode == "auto":
                valid_text_tracks = [
                    t for t in subtitle_tracks
                    if t.get("is_text_based", True) and t.get("has_content", True)
                ]
                if valid_text_tracks:
                    effective_mode = "extract_track"
                elif has_burned_in or detected_case == "CASE_C_BURNED_IN_OCR":
                    effective_mode = "ocr_burned_in"
                elif has_audio:
                    effective_mode = "transcribe_audio"
                elif options.get("enable_ocr_fallback"):
                    effective_mode = "ocr_burned_in"
                else:
                    raise RuntimeError(
                        "Video không có track phụ đề hợp lệ, không phát hiện phụ đề ghép cứng và không có track âm thanh. "
                        "Hãy kiểm tra lại hoặc bật chế độ OCR nhận diện chữ trên hình ảnh để xử lý."
                    )

            # Stage 2 & 3: Source Subtitle Acquisition (Extract / OCR / OCR+ASR / ASR)
            if effective_mode == "extract_track":
                extracted_has_vietnamese = self._run_extract_subtitle_stage(
                    job_id=job_id,
                    project_id=project_id,
                    video_path=video_path,
                    subtitle_tracks=subtitle_tracks,
                    selected_subtitle_stream=selected_subtitle_stream,
                    source_language=source_language,
                )
            elif effective_mode == "ocr_burned_in":
                self._run_ocr_stage(
                    job_id=job_id,
                    project_id=project_id,
                    video_path=video_path,
                    duration_seconds=duration_seconds,
                    chunk_duration=chunk_duration,
                    overlap_seconds=overlap_seconds,
                    retry_failed_only=retry_failed_only,
                    source_language=source_language,
                    app_cfg=app_cfg,
                    prov_cfg=prov_cfg,
                    ocr_engine=str(options.get("ocr_engine") or "auto"),
                    reuse_existing_ocr=True,
                )
            elif effective_mode == "ocr_plus_asr":
                if not has_audio or not audio_tracks:
                    raise RuntimeError("Video không có âm thanh để chạy ASR bổ sung khoảng thiếu cho OCR.")
                self._run_ocr_plus_asr_stage(
                    job_id=job_id,
                    project_id=project_id,
                    video_path=video_path,
                    duration_seconds=duration_seconds,
                    selected_audio_stream=selected_audio_stream,
                    extracted_audio_path=extracted_audio_path,
                    chunk_duration=chunk_duration,
                    overlap_seconds=overlap_seconds,
                    retry_failed_only=retry_failed_only,
                    source_language=source_language,
                    custom_vocabulary=list(options.get("custom_vocabulary") or []),
                    app_cfg=app_cfg,
                    prov_cfg=prov_cfg,
                    ocr_engine=str(options.get("ocr_engine") or "auto"),
                    confirm_full_asr_fallback=bool(options.get("confirm_full_asr_fallback", False)),
                )
            else:
                if not has_audio or not audio_tracks:
                    raise RuntimeError("Video không có âm thanh để nhận diện giọng nói. Hãy chuyển sang chế độ OCR nếu video có chữ in trên hình.")
                self._run_audio_transcription_stage(
                    job_id=job_id,
                    project_id=project_id,
                    video_path=video_path,
                    duration_seconds=duration_seconds,
                    selected_audio_stream=selected_audio_stream,
                    extracted_audio_path=extracted_audio_path,
                    chunk_duration=chunk_duration,
                    overlap_seconds=overlap_seconds,
                    source_language=source_language,
                    custom_vocabulary=list(options.get("custom_vocabulary") or []),
                    max_chunk_workers=int(app_cfg.get("max_chunk_workers") or 2),
                    retry_failed_only=retry_failed_only,
                )
            checkpoint["source_ready"] = True
            checkpoint["extracted_has_vietnamese"] = extracted_has_vietnamese
            self._update_job(
                job_id,
                checkpoint_updates={"source_ready": True, "extracted_has_vietnamese": extracted_has_vietnamese},
            )

        self._check_cancelled(job_id)

        # Extract-only mode or already-Vietnamese embedded subtitle: skip redundant AI translation
        if not bool(options.get("translate_enabled", True)) or extracted_has_vietnamese:
            self._cleanup_job_chunks_audio(job_id)
            with session_scope() as db:
                proj = db.get(Project, project_id)
                if proj:
                    proj.status = "completed"
                active_tr = db.scalar(
                    select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
                )
                if active_tr:
                    segs = db.scalars(select(SubtitleSegment).where(SubtitleSegment.track_id == active_tr.id)).all()
                    for s in segs:
                        if s.review_status == "pending":
                            s.review_status = "ok"
            self._update_job(
                job_id,
                state="COMPLETED",
                progress=100.0,
                message="Hoàn tất trích xuất phụ đề gốc (chế độ chỉ tạo phụ đề gốc — sẵn sàng xuất file hoặc tự dịch).",
                checkpoint_updates={"extract_only_completed": True},
                finished=True,
            )
            add_processing_log("COMPLETED", "Hoàn tất chế độ chỉ tạo phụ đề gốc (không dịch).", "INFO", project_id, job_id)
            return

        self._check_cancelled(job_id)

        # Stage 4: TRANSLATING (Direct translation without slow second-pass AI review)
        if not checkpoint.get("translation_done"):
            t_tr, p_tr = self._stage_begin(job_id, "translating", "Dịch thuật AI")
            self._run_translation_stage(
                job_id=job_id,
                project_id=project_id,
                source_language=source_language,
                target_language=target_language,
                translation_style=translation_style,
                options=options,
                checkpoint=checkpoint,
            )
            checkpoint["translation_done"] = True
            self._update_job(job_id, checkpoint_updates={"translation_done": True})
            self._stage_end(job_id, "translating", t_tr, p_tr, label="Dịch thuật AI")

        self._check_cancelled(job_id)

        # Stage 5: VALIDATING (fast local timestamp/readability checks)
        t_val, p_val = self._stage_begin(job_id, "validating", "Kiểm tra hợp lệ")
        self._update_job(job_id, state="VALIDATING", progress=96.0, message="Đang kiểm tra hợp lệ timestamp và định dạng phụ đề...")
        self._run_validation_stage(job_id, project_id)
        self._stage_end(job_id, "validating", t_val, p_val, label="Kiểm tra hợp lệ")

        # Cleanup temp chunk audio files on full completion to save disk space
        self._cleanup_job_chunks_audio(job_id)

        with session_scope() as db:
            proj = db.get(Project, project_id)
            if proj:
                proj.status = "completed"
        self._update_job(
            job_id,
            state="COMPLETED",
            progress=100.0,
            message="Hoàn tất tạo và dịch phụ đề tiếng Việt!",
            checkpoint_updates={"validation_done": True},
            finished=True,
        )
        add_processing_log("COMPLETED", "Hoàn tất toàn bộ pipeline phụ đề.", "INFO", project_id, job_id)

    @staticmethod
    def _ensure_ocr_project_default_mask(db: Session, project_id: str) -> None:
        proj = db.get(Project, project_id)
        if proj is None:
            return
        try:
            p_style = json.loads(getattr(proj, "subtitle_style_json", "{}") or "{}")
            if not isinstance(p_style, dict):
                p_style = {}
        except Exception:
            p_style = {}
        if "mask_enabled" not in p_style:
            p_style["mask_enabled"] = False
            p_style.setdefault("mask_auto_layout", True)
            p_style.setdefault("mask_auto_size", True)
            p_style["background_enabled"] = False
            p_style.setdefault("back_color", "&H00000000")
            p_style.setdefault("bg_opacity", 1.0)
            proj.subtitle_style_json = json.dumps(p_style, ensure_ascii=False)
        active_tr = db.scalar(
            select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
        )
        if active_tr:
            try:
                tr_style = json.loads(getattr(active_tr, "style_config_json", "{}") or "{}")
                if not isinstance(tr_style, dict):
                    tr_style = {}
            except Exception:
                tr_style = {}
            if not tr_style or "mask_enabled" not in tr_style:
                active_tr.style_config_json = json.dumps(p_style, ensure_ascii=False)

    def _save_segments_to_track(
        self,
        project_id: str,
        track_name: str,
        source_kind: str,
        language: str,
        cues: List[SubtitleCue] | List[MergedSegment],
        stream_index: Optional[int] = None,
    ) -> str:
        with session_scope() as db:
            existing_tracks = db.scalars(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id)).all()
            for tr in existing_tracks:
                tr.is_active = False

            track = SubtitleTrack(
                project_id=project_id,
                name=track_name,
                source_kind=source_kind,
                language=language,
                stream_index=stream_index,
                is_active=True,
            )
            db.add(track)
            db.flush()

            for idx, cue in enumerate(cues, start=1):
                orig = (getattr(cue, "original_text", None) or getattr(cue, "text", "") or "").strip()
                trans = (getattr(cue, "translated_text", "") or "").strip()
                if not orig and not trans:
                    continue
                if is_credit_or_metadata_line(orig, trans):
                    continue
                cue_bbox = getattr(cue, "bbox", None)
                db.add(
                    SubtitleSegment(
                        project_id=project_id,
                        track_id=track.id,
                        segment_index=idx,
                        start_seconds=round(max(0.0, float(cue.start_seconds)), 3),
                        end_seconds=round(max(float(cue.start_seconds) + 0.1, float(cue.end_seconds)), 3),
                        original_text=orig,
                        translated_text=trans,
                        speaker_id=getattr(cue, "speaker_id", None),
                        confidence=getattr(cue, "confidence", None),
                        review_status="ok" if trans else "pending",
                        region_id=str(getattr(cue, "region_id", None) or "default"),
                        bbox_json=json.dumps(cue_bbox, ensure_ascii=False) if isinstance(cue_bbox, dict) else None,
                    )
                )
            if source_kind == "ocr":
                self._ensure_ocr_project_default_mask(db, project_id)
            return track.id

    def _upsert_live_ocr_track(
        self,
        project_id: str,
        language: str,
        cues: List[SubtitleCue] | List[MergedSegment],
        *,
        preserve_locked: bool = True,
    ) -> str:
        from app.media.ocr import _is_same_or_partial_cue, _pick_cleaner_cue_text

        with session_scope() as db:
            track = db.scalar(
                select(SubtitleTrack).where(
                    SubtitleTrack.project_id == project_id,
                    SubtitleTrack.is_active.is_(True),
                    SubtitleTrack.source_kind == "ocr",
                )
            )
            if not track:
                existing_tracks = db.scalars(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id)).all()
                for tr in existing_tracks:
                    tr.is_active = False
                track = SubtitleTrack(
                    project_id=project_id,
                    name="Phụ đề OCR từ hình ảnh",
                    source_kind="ocr",
                    language=language or "auto",
                    is_active=True,
                )
                db.add(track)
                db.flush()
                existing_segs: List[SubtitleSegment] = []
            else:
                existing_segs = list(
                    db.scalars(
                        select(SubtitleSegment)
                        .where(SubtitleSegment.track_id == track.id)
                        .order_by(SubtitleSegment.start_seconds, SubtitleSegment.segment_index)
                    ).all()
                )

            locked_segs = (
                [
                    s
                    for s in existing_segs
                    if (s.translated_text or "").strip() or s.review_status in {"edited", "approved"}
                ]
                if preserve_locked
                else []
            )
            if not locked_segs:
                db.query(SubtitleSegment).filter(SubtitleSegment.track_id == track.id).delete()
                kept_prefix: List[SubtitleSegment] = []
                locked_horizon = -1.0
            else:
                locked_horizon = max(float(s.end_seconds) for s in locked_segs)
                kept_prefix = [
                    s
                    for s in existing_segs
                    if float(s.end_seconds) <= locked_horizon + 0.05
                    or (s.translated_text or "").strip()
                    or s.review_status in {"edited", "approved"}
                ]
                kept_ids = {s.id for s in kept_prefix}
                drop_ids = [s.id for s in existing_segs if s.id not in kept_ids]
                if drop_ids:
                    db.query(SubtitleSegment).filter(SubtitleSegment.id.in_(drop_ids)).delete(synchronize_session=False)
                for idx_k, ks in enumerate(kept_prefix, start=1):
                    ks.segment_index = idx_k

            next_idx = len(kept_prefix) + 1
            last_kept = kept_prefix[-1] if kept_prefix else None
            for cue in cues:
                orig = (getattr(cue, "original_text", None) or getattr(cue, "text", "") or "").strip()
                if not orig:
                    continue
                if is_credit_or_metadata_line(orig):
                    continue
                st_s = round(max(0.0, float(cue.start_seconds)), 3)
                en_s = round(max(st_s + 0.1, float(cue.end_seconds)), 3)
                if kept_prefix and st_s < locked_horizon - 0.05:
                    continue
                if last_kept is not None:
                    gap = st_s - float(last_kept.end_seconds)
                    if gap <= 1.2 and _is_same_or_partial_cue(last_kept.original_text or "", orig, had_gap=(gap > 0.2)):
                        last_kept.end_seconds = round(max(float(last_kept.end_seconds), en_s), 3)
                        last_kept.original_text = _pick_cleaner_cue_text(last_kept.original_text or "", orig)
                        continue
                cue_bbox = getattr(cue, "bbox", None)
                seg = SubtitleSegment(
                    project_id=project_id,
                    track_id=track.id,
                    segment_index=next_idx,
                    start_seconds=st_s,
                    end_seconds=en_s,
                    original_text=orig,
                    translated_text="",
                    speaker_id=getattr(cue, "speaker_id", None),
                    confidence=getattr(cue, "confidence", None),
                    review_status="pending",
                    region_id=str(getattr(cue, "region_id", None) or "default"),
                    bbox_json=json.dumps(cue_bbox, ensure_ascii=False) if isinstance(cue_bbox, dict) else None,
                )
                db.add(seg)
                last_kept = seg
                next_idx += 1
            self._ensure_ocr_project_default_mask(db, project_id)
            return track.id

    def _run_extract_subtitle_stage(
        self,
        *,
        job_id: str,
        project_id: str,
        video_path: Path,
        subtitle_tracks: List[dict],
        selected_subtitle_stream: Optional[int],
        source_language: str,
    ) -> bool:
        settings = get_settings()
        text_tracks = [t for t in subtitle_tracks if t.get("is_text_based", True)]
        valid_text_tracks = [t for t in text_tracks if t.get("has_content", True)]
        candidate_tracks = valid_text_tracks or text_tracks
        if not candidate_tracks:
            raise RuntimeError("Video không có subtitle track dạng văn bản để trích xuất.")

        target_track = None
        if selected_subtitle_stream is not None:
            for t in text_tracks:
                if t.get("index") == selected_subtitle_stream:
                    target_track = t
                    break
        if target_track is None:
            target_track = next((t for t in candidate_tracks if t.get("is_default")), candidate_tracks[0])

        def _extract_cues_for_track(tr: dict) -> List[SubtitleCue]:
            s_idx = int(tr["index"])
            cdc = str(tr.get("codec") or "").lower()
            ext_f = ".ass" if cdc in {"ass", "ssa"} else (".vtt" if cdc == "webvtt" else ".srt")
            out_path = settings.subtitles_dir / f"{project_id}_extracted_{s_idx}{ext_f}"
            extract_subtitle_track(video_path, s_idx, out_path)
            return parse_subtitle_file(out_path)

        stream_idx = int(target_track["index"])
        codec = str(target_track.get("codec") or "").lower()

        self._update_job(
            job_id,
            state="EXTRACTING",
            progress=22.0,
            message=f"Đang trích xuất subtitle track có sẵn (#{stream_idx})...",
        )
        t_ext, p_ext = self._stage_begin(job_id, "extracting", "Trích xuất phụ đề nhúng")

        # Check if video embeds BOTH a Vietnamese track and a hidden Original track (e.g. VietDub soft-sub export)
        vi_track = next((t for t in candidate_tracks if is_vietnamese_track(t)), None)
        orig_track = next(
            (t for t in candidate_tracks if vi_track is None or int(t["index"]) != int(vi_track["index"])),
            None,
        )
        if vi_track is not None and orig_track is not None and not is_vietnamese_track(orig_track):
            vi_cues = _extract_cues_for_track(vi_track)
            orig_cues = _extract_cues_for_track(orig_track)
            if vi_cues and orig_cues:
                paired_cues: List[SubtitleCue] = []
                # Match cues by timestamp midpoint proximity (exact order shortcut when aligned)
                if len(vi_cues) == len(orig_cues) and all(
                    abs(v.start_seconds - o.start_seconds) <= 0.75 for v, o in zip(vi_cues, orig_cues)
                ):
                    for o, v in zip(orig_cues, vi_cues):
                        paired_cues.append(
                            SubtitleCue(
                                start_seconds=v.start_seconds,
                                end_seconds=v.end_seconds,
                                original_text=o.original_text,
                                translated_text=v.original_text,
                            )
                        )
                else:
                    for v in vi_cues:
                        best_o = min(
                            orig_cues,
                            key=lambda o: abs(((o.start_seconds + o.end_seconds) / 2.0) - ((v.start_seconds + v.end_seconds) / 2.0)),
                        )
                        match_dist = abs(((best_o.start_seconds + best_o.end_seconds) / 2.0) - ((v.start_seconds + v.end_seconds) / 2.0))
                        paired_cues.append(
                            SubtitleCue(
                                start_seconds=v.start_seconds,
                                end_seconds=v.end_seconds,
                                original_text=best_o.original_text if match_dist <= 1.5 else "",
                                translated_text=v.original_text,
                            )
                        )
                self._save_segments_to_track(
                    project_id,
                    track_name=f"Phụ đề nhúng (Gốc #{orig_track['index']} + Việt #{vi_track['index']})",
                    source_kind="extracted",
                    language="vi",
                    cues=paired_cues,
                    stream_index=int(vi_track["index"]),
                )
                self._stage_end(job_id, "extracting", t_ext, p_ext, label="Trích xuất phụ đề nhúng")
                add_processing_log(
                    "EXTRACTING",
                    f"Đã ghép {len(paired_cues)} câu từ track gốc (#{orig_track['index']}) và track Tiếng Việt (#{vi_track['index']}) — bỏ qua dịch lại AI.",
                    "INFO",
                    project_id,
                    job_id,
                )
                return True

        cues = _extract_cues_for_track(target_track)
        if not cues:
            raise RuntimeError("Subtitle track trích xuất được nhưng không có câu phụ đề nào.")

        already_vi = is_vietnamese_track(target_track, [c.original_text for c in cues[:25]])
        if already_vi:
            # Check if this single track is actually a Bilingual track (2 lines per cue: 1 VI + 1 non-VI)
            def _has_cjk_or_ascii_non_vi(line: str) -> bool:
                s = (line or "").strip()
                if not s:
                    return False
                return not is_vietnamese_text_sample([s])

            two_line_cues = [
                [ln.strip() for ln in (c.original_text or "").splitlines() if ln.strip()]
                for c in cues
            ]
            multi_lines = [parts for parts in two_line_cues if len(parts) >= 2]
            trans_first_votes = 0
            orig_first_votes = 0
            for parts in multi_lines:
                first_vi = is_vietnamese_text_sample([parts[0]])
                last_vi = is_vietnamese_text_sample([parts[-1]])
                if first_vi and not last_vi:
                    trans_first_votes += 1
                elif last_vi and not first_vi:
                    orig_first_votes += 1

            track_title_lower = (target_track.get("title") or "").lower()
            is_bilingual_single_track = (
                "song ngữ" in track_title_lower
                or "bilingual" in track_title_lower
                or (
                    len(multi_lines) >= max(2, int(len(cues) * 0.35))
                    and (trans_first_votes + orig_first_votes) >= max(2, int(len(multi_lines) * 0.45))
                )
            )

            if is_bilingual_single_track:
                default_trans_first = trans_first_votes >= orig_first_votes
                bilingual_cues: List[SubtitleCue] = []
                for c, parts in zip(cues, two_line_cues):
                    if len(parts) >= 2:
                        first_vi = is_vietnamese_text_sample([parts[0]])
                        last_vi = is_vietnamese_text_sample([parts[-1]])
                        if first_vi and not last_vi:
                            vi_part, orig_part = parts[0], "\n".join(parts[1:])
                        elif last_vi and not first_vi:
                            orig_part, vi_part = "\n".join(parts[:-1]), parts[-1]
                        elif default_trans_first:
                            vi_part, orig_part = parts[0], "\n".join(parts[1:])
                        else:
                            orig_part, vi_part = parts[0], "\n".join(parts[1:])
                        bilingual_cues.append(
                            SubtitleCue(
                                start_seconds=c.start_seconds,
                                end_seconds=c.end_seconds,
                                original_text=orig_part,
                                translated_text=vi_part,
                            )
                        )
                    else:
                        txt = parts[0] if parts else (c.original_text or "").strip()
                        if is_vietnamese_text_sample([txt]) or not _has_cjk_or_ascii_non_vi(txt):
                            bilingual_cues.append(
                                SubtitleCue(start_seconds=c.start_seconds, end_seconds=c.end_seconds, original_text="", translated_text=txt)
                            )
                        else:
                            bilingual_cues.append(
                                SubtitleCue(start_seconds=c.start_seconds, end_seconds=c.end_seconds, original_text=txt, translated_text="")
                            )
                self._save_segments_to_track(
                    project_id,
                    track_name=f"Phụ đề Song ngữ có sẵn (#{stream_idx})",
                    source_kind="extracted",
                    language="vi",
                    cues=bilingual_cues,
                    stream_index=stream_idx,
                )
                self._stage_end(job_id, "extracting", t_ext, p_ext, label="Trích xuất phụ đề nhúng")
                add_processing_log(
                    "EXTRACTING",
                    f"Phụ đề track #{stream_idx} là phụ đề Song ngữ ({len(cues)} câu) — tự động tách Bản gốc sang trái, Tiếng Việt sang phải và bỏ qua dịch AI.",
                    "INFO",
                    project_id,
                    job_id,
                )
                return True

            # Vietnamese-only track: place text on RIGHT column (translated_text), keep LEFT (original_text) empty
            vi_only_cues = [
                SubtitleCue(
                    start_seconds=c.start_seconds,
                    end_seconds=c.end_seconds,
                    original_text="",
                    translated_text=c.original_text,
                )
                for c in cues
            ]
            self._save_segments_to_track(
                project_id,
                track_name=f"Phụ đề Tiếng Việt có sẵn (#{stream_idx})",
                source_kind="extracted",
                language="vi",
                cues=vi_only_cues,
                stream_index=stream_idx,
            )
            self._stage_end(job_id, "extracting", t_ext, p_ext, label="Trích xuất phụ đề nhúng")
            add_processing_log(
                "EXTRACTING",
                f"Phụ đề track #{stream_idx} đã là Tiếng Việt ({len(cues)} câu) — xếp vào cột Tiếng Việt và bỏ qua dịch AI.",
                "INFO",
                project_id,
                job_id,
            )
            return True

        lang = target_track.get("language") or source_language or "auto"
        self._save_segments_to_track(
            project_id,
            track_name=f"Phụ đề trích xuất (#{stream_idx} {lang})",
            source_kind="extracted",
            language=lang,
            cues=cues,
            stream_index=stream_idx,
        )
        self._stage_end(job_id, "extracting", t_ext, p_ext, label="Trích xuất phụ đề nhúng")
        add_processing_log(
            "EXTRACTING",
            f"Đã trích xuất {len(cues)} đoạn phụ đề từ track #{stream_idx} ({codec}).",
            "INFO",
            project_id,
            job_id,
        )
        return False

    def _persist_media_ocr_state(
        self,
        project_id: str,
        *,
        ocr_status: str,
        progress_percent: float = 0.0,
        status_message: str = "",
        segment_count: Optional[int] = None,
        frames_checked: Optional[int] = None,
        frames_with_text: Optional[int] = None,
        frames_empty: Optional[int] = None,
        elapsed_seconds: Optional[float] = None,
        processed_seconds: Optional[float] = None,
        speed_fps: Optional[float] = None,
        eta_seconds: Optional[float] = None,
        ram_mb: Optional[float] = None,
        cpu_percent: Optional[float] = None,
        ocr_mode: Optional[str] = None,
        custom_roi_box: Optional[Dict[str, float]] = None,
        custom_roi_boxes: Optional[List[Dict[str, float]]] = None,
        clear_custom_rois: bool = False,
        resume_checkpoint: Optional[Dict[str, Any]] = None,
        clear_resume_checkpoint: bool = False,
        current_interval_seconds: Optional[float] = None,
        report_dict: Optional[Dict[str, Any]] = None,
        mark_burned_in: Optional[bool] = None,
    ) -> None:
        with session_scope() as db:
            m = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
            if not m:
                return
            try:
                probe_data = json.loads(m.ocr_probe_json or "{}")
                if not isinstance(probe_data, dict):
                    probe_data = {}
            except Exception:
                probe_data = {}
            probe_data["ocr_status"] = ocr_status
            probe_data["progress_percent"] = round(float(progress_percent), 1)
            if status_message:
                probe_data["status_message"] = status_message
            if segment_count is not None:
                probe_data["segment_count"] = int(segment_count)
            if frames_checked is not None:
                probe_data["frames_checked"] = int(frames_checked)
            if frames_with_text is not None:
                probe_data["frames_with_text"] = int(frames_with_text)
            if frames_empty is not None:
                probe_data["frames_empty"] = int(frames_empty)
            if elapsed_seconds is not None:
                probe_data["elapsed_seconds"] = round(float(elapsed_seconds), 1)
            if processed_seconds is not None:
                probe_data["processed_seconds"] = round(float(processed_seconds), 1)
            if speed_fps is not None:
                probe_data["speed_fps"] = round(float(speed_fps), 2)
            if eta_seconds is not None:
                probe_data["eta_seconds"] = round(float(eta_seconds), 1)
            if ram_mb is not None:
                probe_data["ram_mb"] = round(float(ram_mb), 1)
            if cpu_percent is not None:
                probe_data["cpu_percent"] = round(float(cpu_percent), 1)
            if ocr_mode is not None:
                probe_data["ocr_mode"] = ocr_mode
            if clear_custom_rois:
                probe_data.pop("custom_roi_box", None)
                probe_data["custom_roi_boxes"] = []
                probe_data["detected_roi_boxes"] = []
            else:
                if custom_roi_box is not None:
                    probe_data["custom_roi_box"] = custom_roi_box
                if custom_roi_boxes is not None:
                    probe_data["custom_roi_boxes"] = custom_roi_boxes
            if resume_checkpoint is not None:
                probe_data["resume_checkpoint"] = resume_checkpoint
            if clear_resume_checkpoint:
                probe_data.pop("resume_checkpoint", None)
            if current_interval_seconds is not None:
                probe_data["current_interval_seconds"] = round(float(current_interval_seconds), 1)
            if report_dict is not None:
                probe_data["report"] = report_dict
                probe_data["avg_confidence"] = float(report_dict.get("avg_confidence") or 0.0)
                probe_data["coverage_ratio"] = float(report_dict.get("coverage_ratio") or 0.0)
                probe_data["missing_intervals"] = list(report_dict.get("missing_intervals") or [])
                probe_data["uncertain_gaps"] = bool(report_dict.get("uncertain_gaps", False))
                probe_data["frames_checked"] = int(report_dict.get("frames_sampled") or 0)
                probe_data["frames_with_text"] = int(report_dict.get("frames_with_text") or 0)
                probe_data["frames_empty"] = int(report_dict.get("frames_empty") or 0)
                probe_data["elapsed_seconds"] = round(float(report_dict.get("elapsed_seconds") or 0.0), 1)
            if mark_burned_in is True:
                m.has_burned_in_subtitles = True
                if not m.has_embedded_subtitles and m.detected_case != "CASE_A_SUBTITLE_TRACK":
                    m.detected_case = "CASE_C_BURNED_IN_OCR"
            m.ocr_probe_json = json.dumps(probe_data, ensure_ascii=False)

    def _run_ocr_stage(
        self,
        *,
        job_id: str,
        project_id: str,
        video_path: Path,
        duration_seconds: float,
        chunk_duration: int,
        overlap_seconds: int,
        retry_failed_only: bool,
        source_language: str,
        app_cfg: dict,
        prov_cfg: dict,
        ocr_engine: str,
        reuse_existing_ocr: bool = False,
    ) -> None:
        if reuse_existing_ocr and not retry_failed_only:
            with session_scope() as db:
                media_chk = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
                ocr_status_val = ""
                if media_chk and media_chk.ocr_probe_json:
                    try:
                        ocr_status_val = str(json.loads(media_chk.ocr_probe_json).get("ocr_status") or "")
                    except Exception:
                        ocr_status_val = ""
                ocr_done = ocr_status_val not in {"extracting", "paused", "cancelled", "failed"}
                existing_track = db.scalar(
                    select(SubtitleTrack).where(
                        SubtitleTrack.project_id == project_id,
                        SubtitleTrack.is_active.is_(True),
                        SubtitleTrack.source_kind == "ocr",
                    )
                )
                chunk_rows = db.scalars(select(JobChunk).where(JobChunk.job_id == job_id)).all()
                all_chunks_done = bool(chunk_rows) and all(
                    ch.status == "COMPLETED" and ch.raw_transcript_json is not None for ch in chunk_rows
                )
                if existing_track:
                    existing_segs = db.scalars(
                        select(SubtitleSegment).where(SubtitleSegment.track_id == existing_track.id)
                    ).all()
                    has_preserved_translations = any(
                        bool((s.translated_text or "").strip()) or s.review_status in {"edited", "approved"}
                        for s in existing_segs
                    )
                    if len(existing_segs) > 0 and (ocr_done or (all_chunks_done and has_preserved_translations)):
                        prev_ocr_sec = None
                        try:
                            if media_chk and media_chk.ocr_probe_json:
                                val = json.loads(media_chk.ocr_probe_json).get("elapsed_seconds")
                                if val is not None:
                                    prev_ocr_sec = float(val)
                        except Exception:
                            prev_ocr_sec = None
                        if media_chk and media_chk.ocr_probe_json and ocr_status_val == "extracting":
                            self._persist_media_ocr_state(
                                project_id,
                                ocr_status="extracted",
                                progress_percent=100.0,
                                status_message=f"Giữ nguyên {len(existing_segs)} câu phụ đề OCR hiện có.",
                                segment_count=len(existing_segs),
                            )
                        self._stage_end(
                            job_id,
                            "ocr",
                            time.monotonic(),
                            label="Quét OCR phụ đề",
                            status="completed",
                            elapsed_override=prev_ocr_sec if prev_ocr_sec is not None else 0.0,
                        )
                        self._update_job(
                            job_id,
                            state="EXTRACTING",
                            progress=54.0,
                            message=f"Sử dụng {len(existing_segs)} câu phụ đề OCR đã trích xuất và kiểm tra.",
                        )
                        add_processing_log(
                            "EXTRACTING",
                            f"Tái sử dụng {len(existing_segs)} đoạn phụ đề OCR đã trích xuất trước đó.",
                            "INFO",
                            project_id,
                            job_id,
                        )
                        return

        ocr_preview_manager.cancel_extraction(project_id, reason="preempted")
        t_ocr, p_ocr = self._stage_begin(job_id, "ocr", "Quét OCR phụ đề")
        self._update_job(
            job_id,
            state="EXTRACTING",
            progress=16.0,
            message="Đang chuẩn bị quét OCR phụ đề ghép cứng theo từng phân đoạn...",
        )
        sample_fps = float(app_cfg.get("ocr_fps") or 2.0)
        roi_bottom_ratio = float(app_cfg.get("ocr_roi_bottom_ratio") or 0.28)
        ocr_mode = str(app_cfg.get("ocr_mode") or "balanced")
        custom_roi_box: Optional[Dict[str, float]] = None
        custom_roi_boxes: Optional[List[Dict[str, float]]] = None
        with session_scope() as db:
            media_row = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
            if media_row and media_row.ocr_probe_json:
                try:
                    probe = json.loads(media_row.ocr_probe_json)
                    if isinstance(probe.get("custom_roi_box"), dict):
                        custom_roi_box = probe["custom_roi_box"]
                    if isinstance(probe.get("custom_roi_boxes"), list):
                        custom_roi_boxes = [x for x in probe["custom_roi_boxes"] if isinstance(x, dict)]
                    if probe.get("ocr_mode") in {"fast", "balanced", "accurate"}:
                        ocr_mode = str(probe["ocr_mode"])
                except Exception:
                    pass
        self._persist_media_ocr_state(
            project_id,
            ocr_status="extracting",
            progress_percent=5.0,
            status_message="Đang chờ hàng đợi OCR và trích xuất phụ đề...",
            ocr_mode=ocr_mode,
        )

        # 1. Plan OCR chunks in DB (supports long 1-3h videos + checkpoint/resume)
        with session_scope() as db:
            existing_chunks = db.scalars(
                select(JobChunk).where(JobChunk.job_id == job_id).order_by(JobChunk.chunk_index)
            ).all()

        if not existing_chunks:
            ocr_overlap = min(6, max(2, overlap_seconds)) if duration_seconds > 45.0 else 0
            planned = plan_audio_chunks(
                duration_seconds,
                silences=[],
                chunk_duration_seconds=max(30, int(chunk_duration or 600)),
                overlap_seconds=ocr_overlap,
                max_provider_seconds=1800,
            )
            with session_scope() as db:
                for p in planned:
                    db.add(
                        JobChunk(
                            job_id=job_id,
                            chunk_index=p.chunk_index,
                            start_seconds=p.start_seconds,
                            end_seconds=p.end_seconds,
                            overlap_start_seconds=p.overlap_start_seconds,
                            overlap_end_seconds=p.overlap_end_seconds,
                            status="PENDING",
                        )
                    )
                job = db.get(Job, job_id)
                if job:
                    job.total_chunks = len(planned)
                    job.completed_chunks = 0
                    job.failed_chunks = 0
            add_processing_log(
                "EXTRACTING",
                f"Đã chia video thành {len(planned)} chunk OCR (hỗ trợ checkpoint/resume).",
                "INFO",
                project_id,
                job_id,
            )

        with session_scope() as db:
            chunks = db.scalars(
                select(JobChunk).where(JobChunk.job_id == job_id).order_by(JobChunk.chunk_index)
            ).all()
            pending_chunks = []
            for ch in chunks:
                if ch.status == "COMPLETED" and ch.raw_transcript_json is not None:
                    continue
                if retry_failed_only and ch.status not in {"FAILED", "PENDING"}:
                    continue
                pending_chunks.append(
                    {
                        "id": ch.id,
                        "chunk_index": ch.chunk_index,
                        "start_seconds": float(ch.start_seconds),
                        "end_seconds": float(ch.end_seconds),
                    }
                )
            total_count = len(chunks)

        # 2. Run OCR chunk-by-chunk with persistent checkpoints + live DB subtitle flushing
        for item in pending_chunks:
            self._check_cancelled(job_id)
            chunk_idx = item["chunk_index"]
            prior_cues_dicts: List[Dict[str, Any]] = []
            resume_from_abs: Optional[float] = None
            with session_scope() as db:
                job_row = db.get(Job, job_id)
                if job_row and job_row.checkpoint_data_json:
                    try:
                        cp_data = json.loads(job_row.checkpoint_data_json)
                        p_info = (cp_data.get("ocr_partial_chunks") or {}).get(str(chunk_idx))
                        if isinstance(p_info, dict):
                            prior_cues_dicts = list(p_info.get("cues") or [])
                            last_rel_s = float(p_info.get("last_seconds") or 0.0)
                            if last_rel_s > 0.5:
                                resume_from_abs = min(
                                    float(item["end_seconds"]) - 0.5,
                                    float(item["start_seconds"]) + last_rel_s,
                                )
                    except Exception:
                        pass
                ch = db.get(JobChunk, item["id"])
                if ch:
                    ch.status = "RUNNING"
                    ch.error_message = None

            def _combine_chunk_dicts(live_cues: List[SubtitleCue]) -> List[Dict[str, Any]]:
                combined = list(prior_cues_dicts)
                for c in live_cues:
                    d = {
                        "start_seconds": c.start_seconds,
                        "end_seconds": c.end_seconds,
                        "text": c.original_text,
                        "speaker_id": None,
                        "confidence": c.confidence,
                        "region_id": getattr(c, "region_id", "default") or "default",
                        "bbox": getattr(c, "bbox", None),
                    }
                    if combined and str(combined[-1].get("text", "")).strip() == d["text"].strip() and (d["start_seconds"] - float(combined[-1].get("end_seconds", 0.0))) <= 0.5:
                        combined[-1]["end_seconds"] = max(float(combined[-1].get("end_seconds", 0.0)), d["end_seconds"])
                    else:
                        combined.append(d)
                return combined

            def _flush_live_cues(live_cues: List[SubtitleCue], abs_t_sec: float, _cidx: int = chunk_idx, _item: Dict[str, Any] = item) -> None:
                combined_dicts = _combine_chunk_dicts(live_cues)
                rel_t = max(0.0, float(abs_t_sec) - float(_item["start_seconds"]))
                with session_scope() as db:
                    job_row = db.get(Job, job_id)
                    if job_row:
                        try:
                            cp = json.loads(job_row.checkpoint_data_json or "{}")
                        except Exception:
                            cp = {}
                        partials = cp.get("ocr_partial_chunks") or {}
                        partials[str(_cidx)] = {"last_seconds": round(rel_t, 3), "cues": combined_dicts}
                        cp["ocr_partial_chunks"] = partials
                        job_row.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)
                    all_c = db.scalars(select(JobChunk).where(JobChunk.job_id == job_id).order_by(JobChunk.chunk_index)).all()
                    live_chunk_outputs = []
                    for c in all_c:
                        if c.chunk_index == _cidx:
                            segs_data = combined_dicts
                        elif c.status == "COMPLETED" and c.raw_transcript_json:
                            segs_data = json.loads(c.raw_transcript_json)
                        else:
                            segs_data = []
                        if segs_data:
                            live_chunk_outputs.append(
                                {
                                    "chunk_index": c.chunk_index,
                                    "start_seconds": c.start_seconds,
                                    "overlap_start_seconds": c.overlap_start_seconds,
                                    "overlap_end_seconds": c.overlap_end_seconds,
                                    "segments": segs_data,
                                }
                            )
                if live_chunk_outputs:
                    merged_live = merge_chunk_transcripts(live_chunk_outputs)
                    if merged_live:
                        self._upsert_live_ocr_track(project_id, source_language or "auto", merged_live)
                        self._persist_media_ocr_state(
                            project_id,
                            ocr_status="extracting",
                            segment_count=len(merged_live),
                        )

            def _prog(pct: float, msg: str, _cidx: int = chunk_idx) -> None:
                with session_scope() as db:
                    all_c = db.scalars(select(JobChunk).where(JobChunk.job_id == job_id)).all()
                    done_c = sum(1 for c in all_c if c.status == "COMPLETED")
                base_pct = 18.0 + ((done_c + pct / 100.0) / max(1, total_count)) * 36.0
                self._update_job(
                    job_id,
                    state="EXTRACTING",
                    progress=min(55.0, base_pct),
                    message=f"OCR phân đoạn {_cidx + 1}/{total_count}: {msg}",
                )

            def _stats(st: Dict[str, Any], _cidx: int = chunk_idx) -> None:
                self._persist_media_ocr_state(
                    project_id,
                    ocr_status="extracting",
                    progress_percent=min(98.0, float(st.get("progress_percent") or 0.0)),
                    status_message=f"Phân đoạn {_cidx + 1}/{total_count}: {st.get('message') or ''}",
                    frames_checked=int(st.get("frames_checked") or 0),
                    frames_with_text=int(st.get("frames_with_text") or 0),
                    frames_empty=int(st.get("frames_empty") or 0),
                    elapsed_seconds=float(st.get("elapsed_seconds") or 0.0),
                    current_interval_seconds=float(st.get("current_interval_seconds") or 0.5),
                    ocr_mode=str(st.get("ocr_mode") or ocr_mode),
                    processed_seconds=float(st.get("processed_seconds") or 0.0),
                    speed_fps=float(st.get("speed_fps") or 0.0),
                    eta_seconds=float(st.get("eta_seconds") or 0.0),
                    ram_mb=float(st.get("ram_mb") or 0.0),
                    cpu_percent=float(st.get("cpu_percent") or 0.0),
                )

            slot_acquired = False
            chunk_t0 = time.monotonic()
            try:
                slot_acquired = _ocr_limiter.acquire(lambda: self._get_cancel_event(job_id).is_set())
                if not slot_acquired:
                    raise JobCancelledException("Job đã bị hủy khi đang chờ lượt OCR.")
                if extract_burned_in_subtitles_ocr is not _ORIGINAL_OCR_FN:
                    chunk_cues = extract_burned_in_subtitles_ocr(
                        video_path,
                        sample_fps=sample_fps,
                        roi_bottom_ratio=roi_bottom_ratio,
                        progress_cb=_prog,
                        cancel_check=lambda: self._get_cancel_event(job_id).is_set(),
                        start_seconds=item["start_seconds"],
                        end_seconds=item["end_seconds"],
                        return_relative_timestamps=True,
                    )
                    chunk_rep = OcrExtractionReport(
                        ocr_status="extracted" if chunk_cues else "failed",
                        raw_detections=len(chunk_cues),
                        valid_detections=len(chunk_cues),
                        segments_after_grouping=len(chunk_cues),
                        roi_bottom_ratio=roi_bottom_ratio,
                        sample_fps=sample_fps,
                    )
                else:
                    chunk_cues, chunk_rep = extract_burned_in_subtitles_ocr_with_report(
                        video_path,
                        sample_fps=sample_fps,
                        roi_bottom_ratio=roi_bottom_ratio,
                        progress_cb=_prog,
                        cancel_check=lambda: self._get_cancel_event(job_id).is_set(),
                        start_seconds=item["start_seconds"],
                        end_seconds=item["end_seconds"],
                        return_relative_timestamps=True,
                        stats_cb=_stats,
                        ocr_mode=ocr_mode,
                        roi_box=custom_roi_box,
                        roi_boxes=custom_roi_boxes,
                        auto_detect_region=(custom_roi_box is None and not custom_roi_boxes),
                        partial_cues_cb=_flush_live_cues,
                        resume_from_seconds=resume_from_abs,
                    )
                if self._get_cancel_event(job_id).is_set():
                    last_abs_t = float(item["start_seconds"]) + max(
                        (float(getattr(c, "end_seconds", 0.0) or 0.0) for c in chunk_cues),
                        default=0.0,
                    )
                    if resume_from_abs is not None:
                        last_rel_prev = max(0.0, float(resume_from_abs) - float(item["start_seconds"]))
                        last_abs_t = max(last_abs_t, float(item["start_seconds"]) + last_rel_prev)
                    _flush_live_cues(chunk_cues, last_abs_t)
                    with session_scope() as db:
                        ch = db.get(JobChunk, item["id"])
                        if ch and ch.status == "RUNNING":
                            ch.status = "PENDING"
                    raise JobCancelledException("OCR bị tạm dừng giữa chunk — đã lưu tiến trình để chạy tiếp.")
                serialized = _combine_chunk_dicts(chunk_cues)
                with session_scope() as db:
                    ch = db.get(JobChunk, item["id"])
                    if ch:
                        ch.status = "COMPLETED"
                        ch.raw_transcript_json = json.dumps(serialized, ensure_ascii=False)
                        ch.error_message = json.dumps(chunk_rep.to_dict(), ensure_ascii=False)
                    job_row = db.get(Job, job_id)
                    if job_row and job_row.checkpoint_data_json:
                        try:
                            cp = json.loads(job_row.checkpoint_data_json)
                            partials = cp.get("ocr_partial_chunks") or {}
                            if str(chunk_idx) in partials:
                                partials.pop(str(chunk_idx), None)
                                cp["ocr_partial_chunks"] = partials
                                job_row.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)
                        except Exception:
                            pass
            except JobCancelledException:
                raise
            except Exception as exc:
                err_text = redact_secrets(str(exc))
                with session_scope() as db:
                    ch = db.get(JobChunk, item["id"])
                    if ch:
                        ch.status = "FAILED"
                        ch.retry_count += 1
                        ch.error_message = err_text
                add_processing_log(
                    "EXTRACTING",
                    f"OCR chunk #{chunk_idx} lỗi: {err_text}",
                    "ERROR",
                    project_id,
                    job_id,
                )
            finally:
                if slot_acquired:
                    _ocr_limiter.release()
                self._record_chunk_timing(job_id, chunk_idx, time.monotonic() - chunk_t0)
                with session_scope() as db:
                    all_c = db.scalars(select(JobChunk).where(JobChunk.job_id == job_id)).all()
                    done_c = sum(1 for c in all_c if c.status == "COMPLETED")
                    fail_c = sum(1 for c in all_c if c.status == "FAILED")
                self._update_job(
                    job_id,
                    state="EXTRACTING",
                    progress=18.0 + (done_c / max(1, total_count)) * 36.0,
                    message=f"Đã hoàn tất OCR {done_c}/{total_count} phân đoạn",
                    completed_chunks=done_c,
                    failed_chunks=fail_c,
                )

        self._check_cancelled(job_id)

        # 3. Verify all OCR chunks succeeded and merge seam overlaps
        chunk_reports: List[Dict[str, Any]] = []
        with session_scope() as db:
            all_chunks = db.scalars(
                select(JobChunk).where(JobChunk.job_id == job_id).order_by(JobChunk.chunk_index)
            ).all()
            failed = [c for c in all_chunks if c.status != "COMPLETED"]
            if failed:
                raise RuntimeError(
                    f"Có {len(failed)}/{len(all_chunks)} phân đoạn OCR thất bại. "
                    "Hãy kiểm tra log hoặc nhấn 'Thử lại chunk lỗi' để tiếp tục từ checkpoint."
                )
            chunk_outputs = []
            for c in all_chunks:
                chunk_outputs.append(
                    {
                        "chunk_index": c.chunk_index,
                        "start_seconds": c.start_seconds,
                        "overlap_start_seconds": c.overlap_start_seconds,
                        "overlap_end_seconds": c.overlap_end_seconds,
                        "segments": json.loads(c.raw_transcript_json or "[]"),
                    }
                )
                if c.error_message:
                    try:
                        parsed_rep = json.loads(c.error_message)
                        if isinstance(parsed_rep, dict):
                            chunk_reports.append(parsed_rep)
                    except Exception:
                        pass

        merged = merge_chunk_transcripts(chunk_outputs)
        merged_cues = [
            SubtitleCue(
                start_seconds=m.start_seconds,
                end_seconds=m.end_seconds,
                original_text=m.original_text,
                confidence=m.confidence,
                region_id=m.region_id,
                bbox=m.bbox,
            )
            for m in merged
        ]
        agg_report = _aggregate_ocr_reports(
            chunk_reports,
            merged_cues,
            duration_seconds=duration_seconds,
            sample_fps=sample_fps,
            roi_bottom_ratio=roi_bottom_ratio,
        )
        self._update_job(job_id, checkpoint_updates={"ocr_report": agg_report})

        if not merged:
            self._persist_media_ocr_state(
                project_id,
                ocr_status="failed",
                progress_percent=100.0,
                status_message=agg_report.get("failure_reason") or "OCR trích xuất ra 0 câu phụ đề.",
                segment_count=0,
                report_dict=agg_report,
            )
            add_processing_log(
                "EXTRACTING",
                f"OCR thất bại (0 câu phụ đề). Debug: sampled={agg_report['frames_sampled']}, raw={agg_report['raw_detections']}, valid={agg_report['valid_detections']}, reasons={agg_report['rejection_reasons']}.",
                "ERROR",
                project_id,
                job_id,
            )
            raise OcrProcessingError(
                agg_report.get("failure_reason")
                or "Không trích xuất được câu phụ đề OCR nào trong vùng quét."
            )

        self._persist_media_ocr_state(
            project_id,
            ocr_status=str(agg_report.get("ocr_status") or "extracted"),
            progress_percent=100.0,
            status_message=f"Đã trích xuất {len(merged)} câu phụ đề OCR.",
            segment_count=len(merged),
            report_dict=agg_report,
            mark_burned_in=True,
        )

        preserve_existing = False
        if reuse_existing_ocr:
            with session_scope() as db:
                act_tr = db.scalar(
                    select(SubtitleTrack).where(
                        SubtitleTrack.project_id == project_id,
                        SubtitleTrack.is_active.is_(True),
                        SubtitleTrack.source_kind == "ocr",
                    )
                )
                if act_tr:
                    act_segs = db.scalars(select(SubtitleSegment).where(SubtitleSegment.track_id == act_tr.id)).all()
                    preserve_existing = any(
                        bool((s.translated_text or "").strip()) or s.review_status in {"edited", "approved"}
                        for s in act_segs
                    )

        if preserve_existing:
            self._upsert_live_ocr_track(
                project_id,
                source_language or "auto",
                merged,
                preserve_locked=True,
            )
        else:
            self._save_segments_to_track(
                project_id,
                track_name="Phụ đề OCR từ hình ảnh",
                source_kind="ocr",
                language=source_language or "auto",
                cues=merged,
            )
        try:
            from app.services.dubbing_service import deduplicate_consecutive_subtitles

            with session_scope() as db:
                act_track = db.scalar(
                    select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
                )
                if act_track:
                    deduplicate_consecutive_subtitles(db, act_track.id)
        except Exception:
            pass
        self._stage_end(job_id, "ocr", t_ocr, p_ocr, label="Quét OCR phụ đề")
        add_processing_log(
            "EXTRACTING",
            (
                f"Hoàn tất OCR ({len(chunk_outputs)} chunk): {len(merged)} câu phụ đề "
                f"(sampled={agg_report['frames_sampled']}, raw={agg_report['raw_detections']}, valid={agg_report['valid_detections']})."
            ),
            "INFO",
            project_id,
            job_id,
        )

    def _run_ocr_plus_asr_stage(
        self,
        *,
        job_id: str,
        project_id: str,
        video_path: Path,
        duration_seconds: float,
        selected_audio_stream: Optional[int],
        extracted_audio_path: Optional[Path],
        chunk_duration: int,
        overlap_seconds: int,
        retry_failed_only: bool,
        source_language: str,
        custom_vocabulary: List[str],
        app_cfg: dict,
        prov_cfg: dict,
        ocr_engine: str,
        confirm_full_asr_fallback: bool,
    ) -> None:
        settings = get_settings()

        # 1. Run or reuse OCR as primary source
        self._run_ocr_stage(
            job_id=job_id,
            project_id=project_id,
            video_path=video_path,
            duration_seconds=duration_seconds,
            chunk_duration=chunk_duration,
            overlap_seconds=overlap_seconds,
            retry_failed_only=retry_failed_only,
            source_language=source_language,
            app_cfg=app_cfg,
            prov_cfg=prov_cfg,
            ocr_engine=ocr_engine,
            reuse_existing_ocr=True,
        )

        with session_scope() as db:
            ocr_track = db.scalar(
                select(SubtitleTrack).where(
                    SubtitleTrack.project_id == project_id,
                    SubtitleTrack.is_active.is_(True),
                )
            )
            ocr_segs = (
                db.scalars(
                    select(SubtitleSegment)
                    .where(SubtitleSegment.track_id == ocr_track.id)
                    .order_by(SubtitleSegment.start_seconds, SubtitleSegment.segment_index)
                ).all()
                if ocr_track
                else []
            )
            ocr_cues = [
                SubtitleCue(
                    start_seconds=float(s.start_seconds),
                    end_seconds=float(s.end_seconds),
                    original_text=s.original_text,
                    confidence=s.confidence,
                )
                for s in ocr_segs
            ]

        cov_ratio, missing_ivs, uncertain_gaps = compute_missing_intervals(
            ocr_cues,
            0.0,
            duration_seconds,
            min_gap_seconds=4.0,
        )
        if uncertain_gaps and not confirm_full_asr_fallback:
            raise RuntimeError(
                f"Độ phủ phụ đề OCR hiện thấp ({int(round(cov_ratio * 100))}%) nên không thể xác định khoảng thiếu một cách tin cậy. "
                "Vui lòng xác nhận trước khi chạy ASR toàn bộ hoặc chỉnh lại vùng OCR."
            )

        if not missing_ivs:
            add_processing_log(
                "EXTRACTING",
                f"OCR đã bao phủ đầy đủ video ({len(ocr_cues)} câu, {int(round(cov_ratio * 100))}%), không cần chạy ASR bổ sung.",
                "INFO",
                project_id,
                job_id,
            )
            return

        # 2. Extract master audio only when needed for missing intervals
        master_audio = extracted_audio_path
        if not master_audio or not master_audio.is_file():
            self._update_job(
                job_id,
                state="EXTRACTING",
                progress=54.0,
                message=f"Đang trích xuất audio để chạy ASR bổ sung {len(missing_ivs)} khoảng thiếu...",
            )
            master_audio = settings.audio_dir / f"{project_id}_master.wav"
            extract_audio(video_path, master_audio, audio_stream_index=selected_audio_stream)
            with session_scope() as db:
                m = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
                if m:
                    m.extracted_audio_path = str(master_audio)

        # 3. Transcribe ONLY missing windows and avoid duplicating or overwriting OCR segments
        t_gap_asr, p_gap_asr = self._stage_begin(job_id, "transcribing", "Nhận diện bổ sung (ASR)")
        asr_added: List[MergedSegment] = []
        with session_scope() as db:
            provider = (
                self.transcription_factory(db)
                if self.transcription_factory
                else get_transcription_provider(db)
            )

        for idx, gap in enumerate(missing_ivs):
            self._check_cancelled(job_id)
            win_start = round(max(0.0, float(gap["start_seconds"]) - 0.4), 3)
            win_end = round(min(duration_seconds, float(gap["end_seconds"]) + 0.4), 3)
            if win_end - win_start < 1.0:
                continue

            self._update_job(
                job_id,
                state="TRANSCRIBING",
                progress=55.0 + ((idx + 0.5) / max(1, len(missing_ivs))) * 5.0,
                message=f"Chạy ASR bổ sung khoảng thiếu {idx + 1}/{len(missing_ivs)} ({win_start:.0f}s–{win_end:.0f}s)...",
            )
            gap_audio = settings.chunks_dir / job_id / f"ocr_gap_{idx:03d}.mp3"
            split_audio_chunk(master_audio, win_start, win_end, gap_audio)
            tx_res = provider.transcribe_audio(
                gap_audio,
                source_language=source_language,
                custom_vocabulary=custom_vocabulary,
                enable_diarization=True,
            )
            for s in tx_res.segments:
                text = (s.text or "").strip()
                if not text:
                    continue
                abs_st = round(max(0.0, win_start + float(s.start_seconds)), 3)
                abs_en = round(min(duration_seconds, max(abs_st + 0.25, win_start + float(s.end_seconds))), 3)

                # Guard: never overwrite or duplicate high-confidence OCR cues
                overlaps_ocr = False
                for oc in ocr_cues:
                    ov = min(oc.end_seconds, abs_en) - max(oc.start_seconds, abs_st)
                    if ov > 0.25 and (oc.confidence or 0.85) >= 0.45:
                        overlaps_ocr = True
                        break
                    if abs(oc.start_seconds - abs_st) < 2.5 and _text_similarity(oc.original_text, text) >= 0.68:
                        overlaps_ocr = True
                        break
                if overlaps_ocr:
                    continue

                spk_label = f"[ASR bổ sung] {s.speaker_id}".strip() if s.speaker_id else "[ASR bổ sung]"
                asr_added.append(
                    MergedSegment(
                        start_seconds=abs_st,
                        end_seconds=abs_en,
                        original_text=text,
                        speaker_id=spk_label,
                        confidence=s.confidence,
                    )
                )

        combined: List[MergedSegment] = [
            MergedSegment(
                start_seconds=oc.start_seconds,
                end_seconds=oc.end_seconds,
                original_text=oc.original_text,
                speaker_id=None,
                confidence=oc.confidence,
            )
            for oc in ocr_cues
        ] + asr_added
        self._stage_end(job_id, "transcribing", t_gap_asr, p_gap_asr, label="Nhận diện bổ sung (ASR)")
        combined.sort(key=lambda seg: (seg.start_seconds, seg.end_seconds))

        self._save_segments_to_track(
            project_id,
            track_name="Phụ đề OCR + ASR bổ sung khoảng thiếu",
            source_kind="ocr_plus_asr",
            language=source_language or "auto",
            cues=combined,
        )
        add_processing_log(
            "EXTRACTING",
            f"Kết hợp OCR ({len(ocr_cues)} câu) + ASR bổ sung ({len(asr_added)} câu trên {len(missing_ivs)} khoảng thiếu).",
            "INFO",
            project_id,
            job_id,
        )

    def _run_audio_transcription_stage(
        self,
        *,
        job_id: str,
        project_id: str,
        video_path: Path,
        duration_seconds: float,
        selected_audio_stream: Optional[int],
        extracted_audio_path: Optional[Path],
        chunk_duration: int,
        overlap_seconds: int,
        source_language: str,
        custom_vocabulary: List[str],
        max_chunk_workers: int,
        retry_failed_only: bool,
    ) -> None:
        settings = get_settings()

        # 1. Extract master audio if missing
        t_aud, p_aud = self._stage_begin(job_id, "audio_extract", "Tách & chia audio")
        master_audio = extracted_audio_path
        if not master_audio or not master_audio.is_file():
            self._update_job(job_id, state="EXTRACTING", progress=12.0, message="Đang trích xuất âm thanh từ video...")
            master_audio = settings.audio_dir / f"{project_id}_master.wav"
            extract_audio(video_path, master_audio, audio_stream_index=selected_audio_stream)
            with session_scope() as db:
                m = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
                if m:
                    m.extracted_audio_path = str(master_audio)
            add_processing_log("EXTRACTING", f"Đã trích xuất audio chuẩn 16kHz: {master_audio.name}", "INFO", project_id, job_id)

        self._check_cancelled(job_id)

        # 2. Plan chunks if not already created in DB (supports Resume!)
        with session_scope() as db:
            existing_chunks = db.scalars(
                select(JobChunk).where(JobChunk.job_id == job_id).order_by(JobChunk.chunk_index)
            ).all()

        if not existing_chunks:
            self._update_job(job_id, state="EXTRACTING", progress=18.0, message="Đang phân tích khoảng nghỉ và chia đoạn audio...")
            silences = detect_silences(master_audio)
            with session_scope() as db:
                pcfg = get_provider_config(db)
                tx_model = str(pcfg.get("gemini_transcription_model") or "gemini-3.5-transcribe")
            # Dedicated transcribe model caps at 30m with diarization/timestamps; leave safety buffer
            max_prov_sec = 1740 if "transcribe" in tx_model.lower() else 3600
            planned = plan_audio_chunks(
                duration_seconds,
                silences=silences,
                chunk_duration_seconds=chunk_duration,
                overlap_seconds=overlap_seconds,
                max_provider_seconds=max_prov_sec,
            )
            with session_scope() as db:
                for p in planned:
                    chunk_audio = settings.chunks_dir / job_id / f"chunk_{p.chunk_index:04d}.mp3"
                    db.add(
                        JobChunk(
                            job_id=job_id,
                            chunk_index=p.chunk_index,
                            start_seconds=p.start_seconds,
                            end_seconds=p.end_seconds,
                            overlap_start_seconds=p.overlap_start_seconds,
                            overlap_end_seconds=p.overlap_end_seconds,
                            audio_path=str(chunk_audio),
                            status="PENDING",
                        )
                    )
                job = db.get(Job, job_id)
                if job:
                    job.total_chunks = len(planned)
                    job.completed_chunks = 0
                    job.failed_chunks = 0
            add_processing_log("EXTRACTING", f"Đã chia audio thành {len(planned)} chunks (tối ưu theo khoảng nghỉ).", "INFO", project_id, job_id)

        # 3. Cut missing chunk audio files & select chunks that still need transcription
        with session_scope() as db:
            chunks = db.scalars(
                select(JobChunk).where(JobChunk.job_id == job_id).order_by(JobChunk.chunk_index)
            ).all()
            pending_chunks = []
            for ch in chunks:
                if ch.status == "COMPLETED" and ch.raw_transcript_json:
                    continue
                if retry_failed_only and ch.status not in {"FAILED", "PENDING"}:
                    continue
                pending_chunks.append(
                    {
                        "id": ch.id,
                        "chunk_index": ch.chunk_index,
                        "start_seconds": ch.start_seconds,
                        "end_seconds": ch.end_seconds,
                        "audio_path": Path(ch.audio_path) if ch.audio_path else (settings.chunks_dir / job_id / f"chunk_{ch.chunk_index:04d}.mp3"),
                    }
                )
            total_count = len(chunks)

        for item in pending_chunks:
            self._check_cancelled(job_id)
            if not item["audio_path"].is_file():
                split_audio_chunk(master_audio, item["start_seconds"], item["end_seconds"], item["audio_path"])

        self._stage_end(job_id, "audio_extract", t_aud, p_aud, label="Tách & chia audio")
        t_tx, p_tx = self._stage_begin(job_id, "transcribing", "Nhận diện giọng nói (ASR)")
        self._update_job(
            job_id,
            state="TRANSCRIBING",
            progress=25.0,
            message=f"Đang nhận diện lời thoại AI ({total_count - len(pending_chunks)}/{total_count} chunks)...",
            total_chunks=total_count,
        )

        # 4. Transcribe chunks concurrently (bounded)
        tx_pace_lock = threading.Lock()
        tx_started = 0

        def _transcribe_one(chunk_info: dict) -> tuple[str, Optional[str]]:
            nonlocal tx_started
            self._check_cancelled(job_id)
            with tx_pace_lock:
                should_pace = tx_started > 0 and self.transcription_factory is None
                tx_started += 1
            if should_pace:
                self._pace_between_requests(job_id)
            c_t0 = time.monotonic()
            with session_scope() as db:
                ch = db.get(JobChunk, chunk_info["id"])
                if ch:
                    ch.status = "RUNNING"
                    ch.error_message = None
                provider = (
                    self.transcription_factory(db)
                    if self.transcription_factory
                    else get_transcription_provider(db)
                )

            result = provider.transcribe_audio(
                chunk_info["audio_path"],
                source_language=source_language,
                custom_vocabulary=custom_vocabulary,
                enable_diarization=True,
            )
            serialized = [
                {
                    "start_seconds": s.start_seconds,
                    "end_seconds": s.end_seconds,
                    "text": s.text,
                    "speaker_id": s.speaker_id,
                    "confidence": s.confidence,
                }
                for s in result.segments
            ]
            with session_scope() as db:
                ch = db.get(JobChunk, chunk_info["id"])
                if ch:
                    ch.status = "COMPLETED"
                    ch.raw_transcript_json = json.dumps(serialized, ensure_ascii=False)
                    ch.error_message = None
            self._record_chunk_timing(job_id, int(chunk_info["chunk_index"]), time.monotonic() - c_t0)
            return chunk_info["id"], result.detected_language

        detected_langs: List[str] = []
        worker_limit = max(1, min(max_chunk_workers, len(pending_chunks) or 1))
        if pending_chunks:
            with ThreadPoolExecutor(max_workers=worker_limit, thread_name_prefix="vietdub-tx") as pool:
                futures = {pool.submit(_transcribe_one, item): item for item in pending_chunks}
                for fut in as_completed(futures):
                    item = futures[fut]
                    try:
                        _, lang = fut.result()
                        if lang:
                            detected_langs.append(lang)
                    except JobCancelledException:
                        raise
                    except Exception as exc:
                        err_text = redact_secrets(str(exc))
                        with session_scope() as db:
                            ch = db.get(JobChunk, item["id"])
                            if ch:
                                ch.status = "FAILED"
                                ch.retry_count += 1
                                ch.error_message = err_text
                        add_processing_log(
                            "TRANSCRIBING",
                            f"Chunk #{item['chunk_index']} lỗi: {err_text}",
                            "ERROR",
                            project_id,
                            job_id,
                        )
                    finally:
                        with session_scope() as db:
                            all_c = db.scalars(select(JobChunk).where(JobChunk.job_id == job_id)).all()
                            done_c = sum(1 for c in all_c if c.status == "COMPLETED")
                            fail_c = sum(1 for c in all_c if c.status == "FAILED")
                        pct = 25.0 + (done_c / max(1, total_count)) * 35.0
                        self._update_job(
                            job_id,
                            state="TRANSCRIBING",
                            progress=pct,
                            message=f"Đã nhận diện {done_c}/{total_count} đoạn audio",
                            completed_chunks=done_c,
                            failed_chunks=fail_c,
                        )

        self._check_cancelled(job_id)

        # Verify all chunks completed before merging
        with session_scope() as db:
            all_chunks = db.scalars(
                select(JobChunk).where(JobChunk.job_id == job_id).order_by(JobChunk.chunk_index)
            ).all()
            failed = [c for c in all_chunks if c.status != "COMPLETED"]
            if failed:
                raise RuntimeError(
                    f"Có {len(failed)}/{len(all_chunks)} chunk nhận diện thất bại. "
                    "Hãy kiểm tra log hoặc nhấn 'Thử lại chunk lỗi'."
                )
            chunk_outputs = [
                {
                    "chunk_index": c.chunk_index,
                    "start_seconds": c.start_seconds,
                    "overlap_start_seconds": c.overlap_start_seconds,
                    "overlap_end_seconds": c.overlap_end_seconds,
                    "segments": json.loads(c.raw_transcript_json or "[]"),
                }
                for c in all_chunks
            ]

        merged = merge_chunk_transcripts(chunk_outputs)
        if not merged:
            raise RuntimeError("Không nhận diện được lời thoại nào trong audio.")

        resolved_lang = detected_langs[0] if detected_langs else (source_language if source_language != "auto" else "auto")
        self._save_segments_to_track(
            project_id,
            track_name="Phụ đề nhận diện từ audio (AI)",
            source_kind="transcribed",
            language=resolved_lang,
            cues=merged,
        )
        self._update_job(job_id, detected_language=resolved_lang)
        self._stage_end(job_id, "transcribing", t_tx, p_tx, label="Nhận diện giọng nói (ASR)")
        add_processing_log(
            "TRANSCRIBING",
            f"Đã ghép {len(merged)} câu phụ đề từ {len(chunk_outputs)} chunks (ngôn ngữ: {resolved_lang}).",
            "INFO",
            project_id,
            job_id,
        )

    def _run_translation_stage(
        self,
        *,
        job_id: str,
        project_id: str,
        source_language: str,
        target_language: str,
        translation_style: str,
        options: Optional[Dict[str, Any]] = None,
        checkpoint: Optional[Dict[str, Any]] = None,
    ) -> None:
        opts = options or {}
        cp = checkpoint or {}
        retranslate = bool(opts.get("retranslate"))
        model_override = str(opts.get("translation_model") or "").strip() or None
        retranslate_scope = str(opts.get("retranslate_scope") or "all")
        preserve_manual_edits = bool(opts.get("preserve_manual_edits", False))
        selected_ids = {str(x) for x in (opts.get("selected_segment_ids") or []) if x}
        target_track_id = opts.get("target_track_id")
        done_retranslate_ids = {str(x) for x in (cp.get("retranslated_segment_ids") or []) if x}

        with session_scope() as db:
            project = db.get(Project, project_id)
            active_track = (
                db.get(SubtitleTrack, str(target_track_id))
                if target_track_id
                else db.scalar(
                    select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
                )
            )
            if not active_track or active_track.project_id != project_id:
                active_track = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id))
            if not active_track:
                raise RuntimeError("Không tìm thấy track phụ đề để dịch.")
            active_track_id = active_track.id
            segments = db.scalars(
                select(SubtitleSegment)
                .where(SubtitleSegment.track_id == active_track_id)
                .order_by(SubtitleSegment.segment_index)
            ).all()
            glossary_rows = db.scalars(
                select(TranslationGlossary).where(TranslationGlossary.project_id == project_id)
            ).all()
            glossary = [
                {
                    "source_term": g.source_term,
                    "target_term": g.target_term,
                    "category": g.category,
                    "notes": g.notes or "",
                }
                for g in glossary_rows
            ]
            context_summary = (project.context_summary or "") if project else ""
            try:
                characters = json.loads(project.characters_json or "[]") if project else []
            except Exception:
                characters = []

            seg_dicts = []
            for s in segments:
                try:
                    issues = json.loads(s.validation_issues_json or "[]")
                except Exception:
                    issues = []
                seg_dicts.append(
                    {
                        "id": s.id,
                        "segment_index": s.segment_index,
                        "start_seconds": s.start_seconds,
                        "end_seconds": s.end_seconds,
                        "original_text": s.original_text,
                        "translated_text": s.translated_text,
                        "speaker_id": s.speaker_id,
                        "review_status": s.review_status,
                        "validation_issues": issues if isinstance(issues, list) else [],
                    }
                )

            before_snapshot = cp.get("retranslate_before_snapshot")
            if retranslate and not before_snapshot and not done_retranslate_ids and seg_dicts:
                before_snapshot = _capture_track_snapshot(db, active_track_id)

        if retranslate:
            if before_snapshot and not cp.get("retranslate_before_snapshot"):
                self._update_job(job_id, checkpoint_updates={"retranslate_before_snapshot": before_snapshot})
            translatable_dicts = []
            for s in seg_dicts:
                if not (s["original_text"] or "").strip():
                    continue
                if retranslate_scope == "selected":
                    if s["id"] not in selected_ids:
                        continue
                elif retranslate_scope == "untranslated_or_flagged":
                    has_issues = bool(s["validation_issues"])
                    if (
                        (s["translated_text"] or "").strip()
                        and s["review_status"] not in {"pending", "rejected"}
                        and not has_issues
                    ):
                        continue
                    if preserve_manual_edits and s["review_status"] == "edited":
                        continue
                else:
                    if preserve_manual_edits and s["review_status"] == "edited":
                        continue
                translatable_dicts.append(s)
        else:
            translatable_dicts = seg_dicts

        # Auto-skip end-credit / cast / crew cards consistently before calling translation API
        skipped_credit_ids: List[str] = []
        filtered_translatable: List[Dict[str, Any]] = []
        for s in translatable_dicts:
            if s.get("review_status") == "edited":
                filtered_translatable.append(s)
                continue
            if s.get("review_status") == "skipped_credit" or is_credit_or_metadata_line(
                s.get("original_text"), s.get("translated_text")
            ):
                skipped_credit_ids.append(s["id"])
                continue
            filtered_translatable.append(s)
        if skipped_credit_ids:
            with session_scope() as db:
                for sid in skipped_credit_ids:
                    seg_row = db.get(SubtitleSegment, sid)
                    if seg_row and seg_row.review_status != "edited":
                        seg_row.review_status = "skipped_credit"
                        seg_row.review_note = CREDIT_SKIP_REASON
            add_processing_log(
                "TRANSLATING",
                f"Đã tự động bỏ qua {len(skipped_credit_ids)} dòng credit cuối phim khỏi bước dịch phụ đề.",
                "INFO",
                project_id,
                job_id,
            )
        translatable_dicts = filtered_translatable

        total = len(translatable_dicts)
        if total == 0:
            add_processing_log(
                "TRANSLATING",
                "Không có câu phụ đề nào cần dịch.",
                "INFO",
                project_id,
                job_id,
            )
            return

        used_model_label = model_override or "default"
        active_model_override = model_override
        updated_count = 0
        batch_size = 20
        did_translate_batch = False
        self._update_job(
            job_id,
            state="TRANSLATING",
            progress=10.0 if retranslate else 58.0,
            message=f"Đang chuẩn bị dịch phụ đề theo ngữ cảnh (0/{total} câu)...",
        )
        for start_i in range(0, total, batch_size):
            self._check_cancelled(job_id)
            end_i = min(total, start_i + batch_size)
            batch_items = translatable_dicts[start_i:end_i]
            if retranslate:
                pending_items = [item for item in batch_items if item["id"] not in done_retranslate_ids]
                if not pending_items:
                    continue
            else:
                # Resume skip: if every item in this batch already has translated_text, skip API call
                if all((item["translated_text"] or "").strip() for item in batch_items):
                    continue
                pending_items = [item for item in batch_items if not (item["translated_text"] or "").strip()]

            first_full_idx = next((idx for idx, x in enumerate(seg_dicts) if x["id"] == pending_items[0]["id"]), 0)
            last_full_idx = next((idx for idx, x in enumerate(seg_dicts) if x["id"] == pending_items[-1]["id"]), len(seg_dicts) - 1) + 1
            ctx = build_translation_context(
                source_language=source_language,
                target_language=target_language,
                translation_style=translation_style,
                context_summary=context_summary,
                glossary=glossary,
                characters=characters,
                all_segments=seg_dicts,
                batch_start_idx=first_full_idx,
                batch_end_idx=last_full_idx,
            )

            with session_scope() as db:
                translator = (
                    self.translation_factory(db)
                    if self.translation_factory
                    else get_translation_provider(db, model_override=active_model_override)
                )

            req_items = [
                TranslationSegmentRequest(
                    segment_id=item["id"],
                    segment_index=item["segment_index"],
                    start_seconds=item["start_seconds"],
                    end_seconds=item["end_seconds"],
                    original_text=item["original_text"],
                    speaker_id=item["speaker_id"],
                )
                for item in pending_items
            ]
            if did_translate_batch and self.translation_factory is None:
                self._pace_between_requests(job_id)
            res = translator.translate_segments(req_items, ctx)
            did_translate_batch = True
            requested_model = str(getattr(translator, "model", "") or "").strip()
            actual_model = str(res.model_used or "").strip()
            if actual_model:
                used_model_label = actual_model
            if (
                self.translation_factory is None
                and actual_model
                and requested_model
                and actual_model != requested_model
            ):
                active_model_override = actual_model
                if hasattr(translator, "model"):
                    translator.model = actual_model
                add_processing_log(
                    "TRANSLATING",
                    f"Model {requested_model} gặp lỗi/quá tải — tự động hạ xuống {actual_model} theo thứ tự ưu tiên.",
                    "WARNING",
                    project_id,
                    job_id,
                )
            out_map = {t.segment_id: t for t in res.translations}

            def _line_count(txt: str) -> int:
                return len([ln for ln in (txt or "").replace("\r\n", "\n").split("\n") if ln.strip()])

            mismatched_reqs = []
            for req in req_items:
                tr_out = out_map.get(req.segment_id)
                if not tr_out or not tr_out.translated_text:
                    continue
                orig_lc = _line_count(req.original_text)
                trans_lc = _line_count(tr_out.translated_text)
                if orig_lc >= 1 and trans_lc != orig_lc:
                    mismatched_reqs.append(req)

            if mismatched_reqs:
                try:
                    line_spec = ", ".join(
                        f"#{r.segment_index} ({_line_count(r.original_text)} lines)" for r in mismatched_reqs
                    )
                    retry_ctx = ctx.__class__(
                        source_language=ctx.source_language,
                        target_language=ctx.target_language,
                        translation_style=ctx.translation_style,
                        context_summary=(
                            (ctx.context_summary or "")
                            + f"\n[LINE STRUCTURE CORRECTION] Return exact newline count for: {line_spec}. Treat each newline as a mandatory boundary."
                        ).strip(),
                        characters=ctx.characters,
                        glossary=ctx.glossary,
                        previous_segments=ctx.previous_segments,
                        following_segments=ctx.following_segments,
                    )
                    retry_res = translator.translate_segments(mismatched_reqs, retry_ctx)
                    for rt in retry_res.translations:
                        if rt.translated_text:
                            out_map[rt.segment_id] = rt
                except Exception:
                    pass

            with session_scope() as db:
                for item in pending_items:
                    seg_row = db.get(SubtitleSegment, item["id"])
                    tr_out = out_map.get(item["id"])
                    if seg_row and tr_out and tr_out.translated_text:
                        seg_row.translated_text = tr_out.translated_text
                        seg_row.confidence = tr_out.confidence
                        item["translated_text"] = tr_out.translated_text
                        updated_count += 1
                        if retranslate:
                            done_retranslate_ids.add(item["id"])
                        if _line_count(item["original_text"]) >= 1 and _line_count(tr_out.translated_text) != _line_count(item["original_text"]):
                            seg_row.review_status = "pending"
                        else:
                            seg_row.review_status = "ok"

            pct = (10.0 + (end_i / total) * 84.0) if retranslate else (60.0 + (end_i / total) * 34.0)
            msg = (
                f"Đang dịch lại theo ngữ cảnh ({used_model_label}: {end_i}/{total} câu)..."
                if retranslate
                else f"Đang dịch trực tiếp theo ngữ cảnh ({used_model_label}: {end_i}/{total} câu)..."
            )
            self._update_job(
                job_id,
                state="TRANSLATING",
                progress=pct,
                message=msg,
                checkpoint_updates={"retranslated_segment_ids": list(done_retranslate_ids)} if retranslate else None,
            )

        with session_scope() as db:
            tr_segs = db.scalars(
                select(SubtitleSegment)
                .where(SubtitleSegment.track_id == active_track_id)
                .order_by(SubtitleSegment.segment_index)
            ).all()
            media_row = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
            media_dur = float(media_row.duration_seconds) if (media_row and media_row.duration_seconds) else None
            app_cfg = get_app_config(db)
            limits = SubtitleLimits.from_app_config(app_cfg)
            extended_cnt = extend_segment_timings_for_cps(
                [s for s in tr_segs if s.review_status != "skipped_credit"],
                limits,
                media_duration_seconds=media_dur,
            )
        if extended_cnt > 0:
            add_processing_log(
                "TRANSLATING",
                f"Đã tự động nới thời lượng kết thúc cho {extended_cnt} câu vào khoảng trống phía sau để giảm cảnh báo CPS.",
                "INFO",
                project_id,
                job_id,
            )

        if retranslate and updated_count > 0 and before_snapshot:
            with session_scope() as db:
                after_snapshot = _capture_track_snapshot(db, active_track_id)
                record_change_history(
                    db,
                    project_id=project_id,
                    track_id=active_track_id,
                    action="retranslate",
                    summary=f"Dịch lại {updated_count} câu ({used_model_label})",
                    before_snapshot=before_snapshot,
                    after_snapshot=after_snapshot,
                )
                job_row = db.get(Job, job_id)
                if job_row:
                    try:
                        jcp = json.loads(job_row.checkpoint_data_json or "{}")
                        if isinstance(jcp, dict) and "retranslate_before_snapshot" in jcp:
                            jcp.pop("retranslate_before_snapshot", None)
                            job_row.checkpoint_data_json = json.dumps(jcp, ensure_ascii=False)
                    except Exception:
                        pass

        add_processing_log(
            "TRANSLATING",
            f"Đã hoàn tất {'dịch lại' if retranslate else 'dịch'} {updated_count if retranslate else total} câu phụ đề sang tiếng Việt ({used_model_label}).",
            "INFO",
            project_id,
            job_id,
        )

    def _run_review_stage(
        self,
        *,
        job_id: str,
        project_id: str,
        provider_mode: str,
        source_language: str,
        target_language: str,
        translation_style: str,
    ) -> None:
        with session_scope() as db:
            project = db.get(Project, project_id)
            active_track = db.scalar(
                select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
            )
            if not active_track:
                return
            segments = db.scalars(
                select(SubtitleSegment)
                .where(SubtitleSegment.track_id == active_track.id)
                .order_by(SubtitleSegment.segment_index)
            ).all()
            glossary_rows = db.scalars(
                select(TranslationGlossary).where(TranslationGlossary.project_id == project_id)
            ).all()
            glossary = [
                {"source_term": g.source_term, "target_term": g.target_term, "category": g.category, "notes": g.notes or ""}
                for g in glossary_rows
            ]
            context_summary = (project.context_summary or "") if project else ""
            try:
                characters = json.loads(project.characters_json or "[]") if project else []
            except Exception:
                characters = []

            seg_dicts = [
                {
                    "id": s.id,
                    "segment_index": s.segment_index,
                    "start_seconds": s.start_seconds,
                    "end_seconds": s.end_seconds,
                    "original_text": s.original_text,
                    "translated_text": s.translated_text,
                    "speaker_id": s.speaker_id,
                }
                for s in segments
            ]

        if not seg_dicts:
            return

        self._update_job(job_id, state="REVIEWING", progress=82.0, message="Đang kiểm duyệt chất lượng bản dịch bằng Gemini...")
        high_quality = provider_mode in {"gemini_high_quality", "gemini_agy_high_quality"}

        # Gemini Review pass (non-fatal if skipped/warning)
        batch_size = 30
        all_findings: List[tuple[str, Any]] = []
        try:
            with session_scope() as db:
                gem_reviewer = (
                    self.gemini_review_factory(db)
                    if self.gemini_review_factory
                    else get_gemini_review_provider(db)
                )
            for start_i in range(0, len(seg_dicts), batch_size):
                self._check_cancelled(job_id)
                end_i = min(len(seg_dicts), start_i + batch_size)
                batch = seg_dicts[start_i:end_i]
                ctx = build_translation_context(
                    source_language=source_language,
                    target_language=target_language,
                    translation_style=translation_style,
                    context_summary=context_summary,
                    glossary=glossary,
                    characters=characters,
                    all_segments=seg_dicts,
                    batch_start_idx=start_i,
                    batch_end_idx=end_i,
                )
                review_items = [
                    ReviewSegmentItem(
                        segment_id=x["id"],
                        segment_index=x["segment_index"],
                        start_seconds=x["start_seconds"],
                        end_seconds=x["end_seconds"],
                        original_text=x["original_text"],
                        translated_text=x["translated_text"],
                        speaker_id=x["speaker_id"],
                    )
                    for x in batch
                ]
                r_res = gem_reviewer.review_translations(review_items, ctx, high_quality=high_quality)
                for f in r_res.findings:
                    all_findings.append(("gemini", f))
        except JobCancelledException:
            raise
        except Exception as exc:
            add_processing_log("REVIEWING", f"Gemini Review gặp cảnh báo: {redact_secrets(str(exc))}", "WARNING", project_id, job_id)

        # NEVER auto-apply AI suggestions: persist every finding as a Pending suggestion for user approval
        findings_by_seg: Dict[str, List[tuple[str, Any]]] = {}
        for prov_name, f in all_findings:
            findings_by_seg.setdefault(f.segment_id, []).append((prov_name, f))

        with session_scope() as db:
            # Clear stale pending AI suggestions on this track before inserting new ones
            old_pending = db.scalars(
                select(SubtitleSuggestion).where(
                    SubtitleSuggestion.track_id == active_track.id,
                    SubtitleSuggestion.source_provider == "gemini",
                    SubtitleSuggestion.status == "pending",
                )
            ).all()
            for old_sg in old_pending:
                db.delete(old_sg)

            for seg_info in seg_dicts:
                seg_row = db.get(SubtitleSegment, seg_info["id"])
                if not seg_row:
                    continue
                seg_findings = findings_by_seg.get(seg_row.id, [])
                if seg_findings:
                    notes = [f"[{normalize_issue_type(f.issue_type)}] {f.note}" for _, f in seg_findings]
                    seg_row.review_note = " | ".join(notes)
                    seg_row.review_status = "pending"
                    for prov_name, f in seg_findings:
                        norm_issue = normalize_issue_type(f.issue_type)
                        has_sug = bool(f.suggested_translation and f.suggested_translation.strip())
                        db.add(
                            SubtitleSuggestion(
                                project_id=project_id,
                                track_id=active_track.id,
                                segment_id=seg_row.id,
                                source_provider=prov_name,
                                issue_type=norm_issue,
                                severity=f.severity or "warning",
                                reason=f.note,
                                original_text_snapshot=seg_row.original_text,
                                current_translation_snapshot=seg_row.translated_text,
                                suggested_translation=f.suggested_translation.strip() if has_sug else None,
                                action_kind="replace_text" if has_sug else "timing_warning",
                                status="pending",
                            )
                        )
                else:
                    seg_row.review_status = "ok"

    def _run_validation_stage(self, job_id: str, project_id: str) -> None:
        with session_scope() as db:
            active_track = db.scalar(
                select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
            )
            if not active_track:
                return
            app_cfg = get_app_config(db)
            limits = SubtitleLimits.from_app_config(app_cfg)
            segments = db.scalars(
                select(SubtitleSegment)
                .where(SubtitleSegment.track_id == active_track.id)
                .order_by(SubtitleSegment.segment_index)
            ).all()
            issues_map = validate_segments(segments, limits=limits)
            warning_count = 0
            for seg in segments:
                issues = issues_map.get(seg.id, [])
                seg.validation_issues_json = json.dumps(issues, ensure_ascii=False)
                if seg.review_status in {"skipped_credit", "skipped_ad"}:
                    seg.validation_issues_json = json.dumps(issues, ensure_ascii=False)
                    continue
                if issues and seg.review_status in {"pending", "ok"}:
                    seg.review_status = "warning"
                if issues:
                    warning_count += 1
            if warning_count or segments:
                add_processing_log(
                    "VALIDATING",
                    f"Đã kiểm tra {len(segments)} đoạn phụ đề ({warning_count} đoạn có cảnh báo đọc/timestamp).",
                    "INFO",
                    project_id,
                    job_id,
                )

    def _cleanup_job_chunks_audio(self, job_id: str) -> None:
        settings = get_settings()
        chunk_dir = settings.chunks_dir / job_id
        if chunk_dir.is_dir():
            for p in chunk_dir.glob("*.mp3"):
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                chunk_dir.rmdir()
            except Exception:
                pass


def _aggregate_ocr_reports(
    chunk_reports: List[Dict[str, Any]],
    merged_cues: List[SubtitleCue],
    *,
    duration_seconds: float,
    sample_fps: float,
    roi_bottom_ratio: float,
) -> Dict[str, Any]:
    frames_total = max((int(r.get("frames_total_video") or 0) for r in chunk_reports), default=0)
    frames_sampled = sum(int(r.get("frames_sampled") or 0) for r in chunk_reports)
    frames_ocr_executed = sum(int(r.get("frames_ocr_executed") or 0) for r in chunk_reports)
    frames_with_text = sum(int(r.get("frames_with_text") or 0) for r in chunk_reports)
    frames_empty = sum(int(r.get("frames_empty") or 0) for r in chunk_reports)
    frames_reused = sum(int(r.get("frames_reused_active_box") or 0) for r in chunk_reports)
    frames_skipped_unchanged = sum(int(r.get("frames_skipped_unchanged") or 0) for r in chunk_reports)
    frames_skipped_low_edge = sum(int(r.get("frames_skipped_low_edge") or 0) for r in chunk_reports)
    adaptive_slowdown_skips = sum(int(r.get("adaptive_slowdown_skips") or 0) for r in chunk_reports)
    image_error_count = sum(int(r.get("image_error_count") or 0) for r in chunk_reports)
    raw_detections = sum(int(r.get("raw_detections") or 0) for r in chunk_reports)
    valid_detections = sum(int(r.get("valid_detections") or 0) for r in chunk_reports)
    filtered_out = sum(int(r.get("filtered_out") or 0) for r in chunk_reports)
    raw_spans = sum(int(r.get("raw_spans_before_merge") or 0) for r in chunk_reports)
    elapsed_sec = round(sum(float(r.get("elapsed_seconds") or 0.0) for r in chunk_reports), 2)

    rej_reasons: Dict[str, int] = {}
    samples: List[Dict[str, Any]] = []
    img_errors: List[str] = []
    for r in chunk_reports:
        for rk, rv in (r.get("rejection_reasons") or {}).items():
            rej_reasons[rk] = rej_reasons.get(rk, 0) + int(rv)
        for sf in r.get("sample_frames") or []:
            if len(samples) < 40:
                samples.append(sf)
        for ie in r.get("image_error_samples") or []:
            if len(img_errors) < 8:
                img_errors.append(str(ie))

    eff_dur = max(duration_seconds, max((c.end_seconds for c in merged_cues), default=0.0))
    cov_ratio, missing_ivs, uncertain_gaps = compute_missing_intervals(
        merged_cues,
        0.0,
        eff_dur,
        min_gap_seconds=4.0,
    )
    avg_conf = (
        round(sum(float(c.confidence or 0.85) for c in merged_cues) / len(merged_cues), 3)
        if merged_cues
        else 0.0
    )

    failure_reason: Optional[str] = None
    first_failing_stage: Optional[str] = None
    if len(merged_cues) == 0:
        ocr_status = "failed"
        if frames_sampled == 0:
            first_failing_stage = "frame_sampling"
            failure_reason = "Không lấy mẫu được khung hình từ video."
        elif image_error_count > 0 and image_error_count >= frames_ocr_executed:
            first_failing_stage = "image_processing"
            failure_reason = f"Lỗi xử lý ảnh khi chạy OCR ({image_error_count} khung hình lỗi)."
        elif raw_detections == 0:
            first_failing_stage = "rapidocr_inference"
            failure_reason = "RapidOCR không nhận diện được chữ nào trong vùng ROI đã quét (kết quả rỗng)."
        elif valid_detections == 0:
            first_failing_stage = "filtering"
            failure_reason = f"Có {raw_detections} kết quả OCR thô nhưng tất cả bị bộ lọc loại bỏ."
        else:
            first_failing_stage = "temporal_grouping"
            failure_reason = "Có nhận diện chữ nhưng toàn bộ bị loại khi gộp câu hoặc lọc watermark."
    elif avg_conf < 0.55 or (eff_dur >= 20.0 and cov_ratio < 0.12):
        ocr_status = "low_confidence"
    else:
        ocr_status = "extracted"

    sample_interval = round(1.0 / max(0.2, min(5.0, float(sample_fps))), 2)
    return {
        "ocr_status": ocr_status,
        "frames_total_video": frames_total,
        "frames_sampled": frames_sampled,
        "frames_ocr_executed": frames_ocr_executed,
        "frames_with_text": frames_with_text,
        "frames_empty": frames_empty,
        "frames_reused_active_box": frames_reused,
        "frames_skipped_unchanged": frames_skipped_unchanged,
        "frames_skipped_low_edge": frames_skipped_low_edge,
        "adaptive_slowdown_skips": adaptive_slowdown_skips,
        "image_error_count": image_error_count,
        "image_error_samples": img_errors,
        "raw_detections": raw_detections,
        "valid_detections": valid_detections,
        "filtered_out": filtered_out,
        "rejection_reasons": rej_reasons,
        "raw_spans_before_merge": raw_spans,
        "segments_after_grouping": len(merged_cues),
        "avg_confidence": avg_conf,
        "coverage_ratio": cov_ratio,
        "missing_intervals": missing_ivs,
        "uncertain_gaps": uncertain_gaps,
        "sample_frames": samples,
        "failure_reason": failure_reason,
        "first_failing_stage": first_failing_stage,
        "roi_bottom_ratio": round(float(roi_bottom_ratio), 3),
        "sample_fps": round(float(sample_fps), 3),
        "sample_interval_seconds": sample_interval,
        "elapsed_seconds": elapsed_sec,
    }


class OcrPreviewManager:
    """Runs chunked OCR subtitle extraction for pre-translation preview & verification."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._shutting_down = False
        self._cancel_events: Dict[str, threading.Event] = {}
        self._stop_reasons: Dict[str, str] = {}
        self._running_projects: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vietdub-ocr-preview")

    def start_extraction(
        self,
        project_id: str,
        *,
        ocr_engine: str = "auto",
        ocr_mode: Optional[str] = None,
        sample_fps: Optional[float] = None,
        sample_interval_seconds: Optional[float] = None,
        roi_bottom_ratio: Optional[float] = None,
        roi_box: Optional[Dict[str, float]] = None,
        roi_boxes: Optional[List[Dict[str, float]]] = None,
        auto_detect_region: bool = True,
        force_rescan: bool = False,
        sync: bool = False,
    ) -> None:
        with self._lock:
            if self._shutting_down:
                logging.getLogger(__name__).warning("OcrPreviewManager is shutting down; ignoring extraction for %s.", project_id)
                return
            prev_ev = self._cancel_events.get(project_id)
            if prev_ev is not None:
                self._stop_reasons[project_id] = "preempted"
                prev_ev.set()
            ev = threading.Event()
            self._cancel_events[project_id] = ev
            self._stop_reasons.pop(project_id, None)
            self._running_projects.add(project_id)

        eff_fps = sample_fps
        if eff_fps is None and sample_interval_seconds is not None:
            eff_fps = round(1.0 / max(0.2, min(5.0, float(sample_interval_seconds))), 3)

        job_manager._persist_media_ocr_state(
            project_id,
            ocr_status="extracting",
            progress_percent=1.0,
            status_message="Đang chuẩn bị trích xuất câu phụ đề OCR từ video...",
            ocr_mode=ocr_mode,
            custom_roi_box=roi_box,
            custom_roi_boxes=roi_boxes,
            clear_resume_checkpoint=force_rescan,
            frames_checked=0 if force_rescan else None,
            frames_with_text=0 if force_rescan else None,
            frames_empty=0 if force_rescan else None,
            elapsed_seconds=0.0 if force_rescan else None,
        )

        if sync:
            self._run_safe(project_id, ev, ocr_engine, ocr_mode, eff_fps, roi_bottom_ratio, roi_box, roi_boxes, auto_detect_region, force_rescan)
        else:
            self._executor.submit(
                self._run_safe,
                project_id,
                ev,
                ocr_engine,
                ocr_mode,
                eff_fps,
                roi_bottom_ratio,
                roi_box,
                roi_boxes,
                auto_detect_region,
                force_rescan,
            )

    def resume_extraction(self, project_id: str, *, sync: bool = False) -> None:
        self.start_extraction(project_id, force_rescan=False, sync=sync)

    def pause_extraction(self, project_id: str) -> None:
        self.cancel_extraction(project_id, reason="paused")

    def cancel_extraction(self, project_id: str, *, reason: str = "cancelled") -> None:
        with self._lock:
            self._stop_reasons[project_id] = reason
            ev = self._cancel_events.get(project_id)
            if ev:
                ev.set()
            running = project_id in self._running_projects
        if not running and reason in {"paused", "cancelled"}:
            job_manager._persist_media_ocr_state(
                project_id,
                ocr_status=reason,
                status_message=(
                    "Đã tạm dừng trích xuất OCR và giải phóng tài nguyên."
                    if reason == "paused"
                    else "Đã hủy trích xuất OCR và giải phóng tài nguyên."
                ),
            )

    def cancel_and_purge_project(self, project_id: str, timeout_sec: float = 2.0) -> None:
        """Stop any running OCR preview worker for a deleted project without writing backup state."""
        with self._lock:
            self._stop_reasons[project_id] = "preempted"
            ev = self._cancel_events.get(project_id)
            if ev is None:
                ev = threading.Event()
                self._cancel_events[project_id] = ev
            ev.set()

        deadline = time.time() + max(0.0, timeout_sec)
        while time.time() < deadline:
            with self._lock:
                running = project_id in self._running_projects
            if not running:
                break
            time.sleep(0.05)

        with self._lock:
            if project_id not in self._running_projects:
                self._cancel_events.pop(project_id, None)
                self._stop_reasons.pop(project_id, None)

    def ensure_ready(self) -> None:
        """Re-open the executor if lifespan restarts within the same Python process."""
        with self._lock:
            if self._shutting_down:
                self._shutting_down = False
                self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vietdub-ocr-preview")

    def shutdown(self, timeout_sec: float = 5.0) -> bool:
        """Stop accepting new OCR preview jobs, signal pause, wait up to timeout, and shut down executor."""
        log = logging.getLogger(__name__)
        with self._lock:
            self._shutting_down = True
            active_pids = list(self._running_projects)
            for pid in active_pids:
                self._stop_reasons[pid] = "paused"
                ev = self._cancel_events.get(pid)
                if ev is None:
                    ev = threading.Event()
                    self._cancel_events[pid] = ev
                ev.set()

        deadline = time.monotonic() + max(0.0, timeout_sec)
        while time.monotonic() < deadline:
            with self._lock:
                if not self._running_projects:
                    break
            time.sleep(0.05)

        with self._lock:
            still_running = list(self._running_projects)

        drained = len(still_running) == 0
        if not drained:
            log.warning("OcrPreviewManager shutdown timed out with %d task(s) still active: %s", len(still_running), still_running)
        try:
            self._executor.shutdown(wait=drained, cancel_futures=True)
        except Exception as exc:
            log.warning("OcrPreviewManager executor shutdown warning: %s", exc)
        return drained

    def _run_safe(
        self,
        project_id: str,
        cancel_ev: threading.Event,
        ocr_engine: str,
        ocr_mode: Optional[str],
        sample_fps: Optional[float],
        roi_bottom_ratio: Optional[float],
        roi_box: Optional[Dict[str, float]],
        roi_boxes: Optional[List[Dict[str, float]]],
        auto_detect_region: bool,
        force_rescan: bool,
    ) -> None:
        try:
            self._run_extraction(
                project_id,
                cancel_ev=cancel_ev,
                ocr_engine=ocr_engine,
                ocr_mode_override=ocr_mode,
                sample_fps_override=sample_fps,
                roi_bottom_ratio_override=roi_bottom_ratio,
                roi_box_override=roi_box,
                roi_boxes_override=roi_boxes,
                auto_detect_region=auto_detect_region,
                force_rescan=force_rescan,
            )
            if cancel_ev.is_set():
                reason = self._stop_reasons.get(project_id, "cancelled")
                if reason in {"paused", "cancelled"}:
                    job_manager._persist_media_ocr_state(
                        project_id,
                        ocr_status=reason,
                        status_message=(
                            "Đã tạm dừng trích xuất OCR (có thể Tiếp tục từ checkpoint)."
                            if reason == "paused"
                            else "Đã hủy trích xuất OCR và giải phóng tài nguyên."
                        ),
                    )
        except Exception as exc:
            err_msg = redact_secrets(str(exc))
            job_manager._persist_media_ocr_state(
                project_id,
                ocr_status="failed",
                progress_percent=100.0,
                status_message=f"Trích xuất OCR thất bại: {err_msg}",
                segment_count=0,
            )
            add_processing_log("EXTRACTING", f"Lỗi trích xuất OCR preview: {err_msg}", "ERROR", project_id)
        finally:
            with self._lock:
                self._running_projects.discard(project_id)

    def _run_extraction(
        self,
        project_id: str,
        *,
        cancel_ev: threading.Event,
        ocr_engine: str,
        ocr_mode_override: Optional[str],
        sample_fps_override: Optional[float],
        roi_bottom_ratio_override: Optional[float],
        roi_box_override: Optional[Dict[str, float]],
        roi_boxes_override: Optional[List[Dict[str, float]]] = None,
        auto_detect_region: bool = True,
        force_rescan: bool = False,
    ) -> None:
        with session_scope() as db:
            proj = db.get(Project, project_id)
            media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
            if not proj or not media:
                raise RuntimeError("Không tìm thấy dự án hoặc file video.")
            video_path = Path(media.stored_path)
            duration_seconds = float(media.duration_seconds or 0.0)
            source_lang = proj.source_language or "auto"
            app_cfg = get_app_config(db)
            prov_cfg = get_provider_config(db)
            try:
                probe_data = json.loads(media.ocr_probe_json or "{}")
                if not isinstance(probe_data, dict):
                    probe_data = {}
            except Exception:
                probe_data = {}

        eff_mode = str(ocr_mode_override or probe_data.get("ocr_mode") or app_cfg.get("ocr_mode") or "balanced")
        eff_roi_box = roi_box_override or (probe_data.get("custom_roi_box") if isinstance(probe_data.get("custom_roi_box"), dict) else None)
        eff_roi_boxes = roi_boxes_override or (
            [x for x in probe_data.get("custom_roi_boxes", []) if isinstance(x, dict)]
            if isinstance(probe_data.get("custom_roi_boxes"), list)
            else None
        )
        sample_fps = float(sample_fps_override) if sample_fps_override is not None else None
        roi_ratio = float(roi_bottom_ratio_override or app_cfg.get("ocr_roi_bottom_ratio") or 0.28)
        chunk_dur = int(app_cfg.get("chunk_duration_seconds") or 600)
        overlap_sec = int(app_cfg.get("overlap_seconds") or 10)
        ocr_overlap = min(6, max(2, overlap_sec)) if duration_seconds > 45.0 else 0

        planned = plan_audio_chunks(
            max(1.0, duration_seconds),
            silences=[],
            chunk_duration_seconds=max(30, chunk_dur),
            overlap_seconds=ocr_overlap,
            max_provider_seconds=1800,
        )

        resume_cp = {} if force_rescan else (probe_data.get("resume_checkpoint") if isinstance(probe_data.get("resume_checkpoint"), dict) else {})
        start_chunk_idx = int(resume_cp.get("next_chunk_idx") or 0)
        chunk_outputs: List[Dict[str, Any]] = list(resume_cp.get("chunk_outputs") or []) if start_chunk_idx > 0 else []
        chunk_reports: List[Dict[str, Any]] = list(resume_cp.get("chunk_reports") or []) if start_chunk_idx > 0 else []
        last_ui_push = [0.0]

        slot_acquired = _ocr_limiter.acquire(cancel_ev.is_set)
        if not slot_acquired:
            return
        try:
            for idx, p in enumerate(planned):
                if idx < start_chunk_idx:
                    continue
                if cancel_ev.is_set():
                    return

                def _prog(pct: float, msg: str, _idx: int = idx) -> None:
                    import time as _t

                    now = _t.time()
                    if now - last_ui_push[0] < 1.0 and pct < 99.0:
                        return
                    last_ui_push[0] = now
                    overall = min(98.0, ((_idx + pct / 100.0) / max(1, len(planned))) * 100.0)
                    job_manager._persist_media_ocr_state(
                        project_id,
                        ocr_status="extracting",
                        progress_percent=overall,
                        status_message=f"Phân đoạn {_idx + 1}/{len(planned)}: {msg}",
                    )

                def _stats(st: Dict[str, Any], _idx: int = idx) -> None:
                    overall = min(98.0, ((_idx + float(st.get("progress_percent") or 0.0) / 100.0) / max(1, len(planned))) * 100.0)
                    job_manager._persist_media_ocr_state(
                        project_id,
                        ocr_status="extracting",
                        progress_percent=overall,
                        status_message=f"Phân đoạn {_idx + 1}/{len(planned)}: {st.get('message') or ''}",
                        ocr_mode=str(st.get("ocr_mode") or eff_mode),
                        frames_checked=int(st.get("frames_checked") or 0),
                        frames_with_text=int(st.get("frames_with_text") or 0),
                        frames_empty=int(st.get("frames_empty") or 0),
                        elapsed_seconds=float(st.get("elapsed_seconds") or 0.0),
                        processed_seconds=float(st.get("processed_seconds") or 0.0),
                        speed_fps=float(st.get("speed_fps") or 0.0),
                        eta_seconds=float(st.get("eta_seconds") or 0.0),
                        ram_mb=float(st.get("ram_mb") or 0.0),
                        cpu_percent=float(st.get("cpu_percent") or 0.0),
                        current_interval_seconds=float(st.get("current_interval_seconds") or 0.5),
                    )

                if extract_burned_in_subtitles_ocr is not _ORIGINAL_OCR_FN:
                    cues = extract_burned_in_subtitles_ocr(
                        video_path,
                        sample_fps=sample_fps,
                        roi_bottom_ratio=roi_ratio,
                        start_seconds=p.start_seconds,
                        end_seconds=p.end_seconds,
                        return_relative_timestamps=True,
                        progress_cb=_prog,
                        cancel_check=cancel_ev.is_set,
                    )
                    rep = OcrExtractionReport(
                        ocr_status="extracted" if cues else "failed",
                        ocr_mode=eff_mode,
                        frames_sampled=max(1, int(round((p.end_seconds - p.start_seconds) * (sample_fps or 2.0)))),
                        frames_with_text=len(cues),
                        raw_detections=len(cues),
                        valid_detections=len(cues),
                        segments_after_grouping=len(cues),
                        roi_bottom_ratio=roi_ratio,
                        sample_fps=sample_fps or 2.0,
                    )
                else:
                    cues, rep = extract_burned_in_subtitles_ocr_with_report(
                        video_path,
                        sample_fps=sample_fps,
                        roi_bottom_ratio=roi_ratio,
                        start_seconds=p.start_seconds,
                        end_seconds=p.end_seconds,
                        return_relative_timestamps=True,
                        progress_cb=_prog,
                        cancel_check=cancel_ev.is_set,
                        stats_cb=_stats,
                        ocr_mode=eff_mode,
                        roi_box=eff_roi_box,
                        roi_boxes=eff_roi_boxes,
                        auto_detect_region=auto_detect_region,
                    )

                if cancel_ev.is_set():
                    return

                chunk_reports.append(rep.to_dict())
                chunk_outputs.append(
                    {
                        "chunk_index": p.chunk_index,
                        "start_seconds": p.start_seconds,
                        "overlap_start_seconds": p.overlap_start_seconds,
                        "overlap_end_seconds": p.overlap_end_seconds,
                        "segments": [
                            {
                                "start_seconds": c.start_seconds,
                                "end_seconds": c.end_seconds,
                                "text": c.original_text,
                                "speaker_id": None,
                                "confidence": c.confidence,
                                "region_id": getattr(c, "region_id", "default") or "default",
                                "bbox": getattr(c, "bbox", None),
                            }
                            for c in cues
                        ],
                    }
                )
                job_manager._persist_media_ocr_state(
                    project_id,
                    ocr_status="extracting",
                    progress_percent=min(98.0, ((idx + 1) / max(1, len(planned))) * 100.0),
                    resume_checkpoint={"next_chunk_idx": idx + 1, "chunk_outputs": chunk_outputs, "chunk_reports": chunk_reports},
                )
        finally:
            _ocr_limiter.release()

        merged = merge_chunk_transcripts(chunk_outputs)
        merged_cues = [
            SubtitleCue(
                start_seconds=m.start_seconds,
                end_seconds=m.end_seconds,
                original_text=m.original_text,
                confidence=m.confidence,
                region_id=m.region_id,
                bbox=m.bbox,
            )
            for m in merged
        ]
        eff_sample_fps = sample_fps if sample_fps is not None else (float(chunk_reports[0].get("sample_fps") or 2.0) if chunk_reports else 2.0)
        agg_report = _aggregate_ocr_reports(
            chunk_reports,
            merged_cues,
            duration_seconds=duration_seconds,
            sample_fps=eff_sample_fps,
            roi_bottom_ratio=roi_ratio,
        )

        if not merged_cues:
            job_manager._persist_media_ocr_state(
                project_id,
                ocr_status="failed",
                progress_percent=100.0,
                status_message=agg_report.get("failure_reason") or "OCR không tạo được câu phụ đề nào.",
                segment_count=0,
                report_dict=agg_report,
                clear_resume_checkpoint=True,
            )
            add_processing_log(
                "EXTRACTING",
                f"Trích xuất OCR thất bại (0 câu): {agg_report.get('failure_reason')} | Debug={json.dumps(agg_report.get('rejection_reasons', {}))}",
                "WARNING",
                project_id,
            )
            return

        job_manager._save_segments_to_track(
            project_id,
            track_name="Phụ đề OCR từ hình ảnh",
            source_kind="ocr",
            language=source_lang,
            cues=merged_cues,
        )
        try:
            from app.services.dubbing_service import deduplicate_consecutive_subtitles

            with session_scope() as db:
                act_track = db.scalar(
                    select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
                )
                if act_track:
                    deduplicate_consecutive_subtitles(db, act_track.id)
        except Exception:
            pass
        final_status = str(agg_report.get("ocr_status") or "extracted")
        job_manager._persist_media_ocr_state(
            project_id,
            ocr_status=final_status,
            progress_percent=100.0,
            status_message=f"Đã trích xuất {len(merged_cues)} câu phụ đề OCR (độ phủ {int(round(agg_report['coverage_ratio'] * 100))}%).",
            segment_count=len(merged_cues),
            report_dict=agg_report,
            mark_burned_in=True,
            clear_resume_checkpoint=True,
        )
        add_processing_log(
            "EXTRACTING",
            (
                f"Trích xuất OCR xem trước hoàn tất: {len(merged_cues)} câu phụ đề "
                f"(sampled={agg_report['frames_sampled']}, raw={agg_report['raw_detections']}, valid={agg_report['valid_detections']})."
            ),
            "INFO",
            project_id,
        )


job_manager = JobManager()
ocr_preview_manager = OcrPreviewManager()
