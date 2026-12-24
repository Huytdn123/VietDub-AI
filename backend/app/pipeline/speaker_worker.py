"""Background SpeakerJobManager (concurrency=1, CPU-first, RAM-safe, graceful shutdown)."""
from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import select

from app.database import session_scope
from app.models import DubbingProject, SpeakerJob
from app.pipeline.events import job_event_bus
from app.security.secrets import redact_secrets
from app.services.log_service import add_processing_log
from app.services.speaker_engine import DEFAULT_CLUSTER_THRESHOLD, run_audio_diarization
from app.services.speaker_service import (
    _load_existing_anchor_embeddings,
    clear_project_speakers_for_fresh_analysis,
    persist_diarization_result,
    resolve_project_audio_source,
)

logger = logging.getLogger(__name__)


def _serialize_speaker_job(job: SpeakerJob) -> Dict[str, Any]:
    return {
        "id": job.id,
        "dubbing_project_id": job.dubbing_project_id,
        "project_id": job.project_id,
        "state": job.state,
        "progress_percent": job.progress_percent,
        "current_step_message": job.current_step_message,
        "error_message": job.error_message,
        "metrics": json.loads(job.metrics_json or "{}"),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


class SpeakerJobManager:
    """Runs audio-only speaker diarization strictly sequentially to avoid RAM spikes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._shutting_down = False
        self._cancel_events: Dict[str, threading.Event] = {}
        self._running_jobs: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vietdub-speaker")

    def has_active_jobs(self) -> bool:
        with self._lock:
            return len(self._running_jobs) > 0

    def ensure_ready(self) -> None:
        with self._lock:
            if self._shutting_down:
                self._shutting_down = False
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vietdub-speaker")

    def recover_interrupted_jobs(self) -> None:
        with session_scope() as db:
            rows = db.scalars(
                select(SpeakerJob).where(SpeakerJob.state.in_(["PENDING", "RUNNING"]))
            ).all()
            for r in rows:
                r.state = "CANCELLED"
                r.current_step_message = "Ứng dụng đã khởi động lại khi đang phân tích người nói — có thể chạy lại."
                r.finished_at = datetime.now(timezone.utc)

    def shutdown(self, timeout_sec: float = 5.0) -> bool:
        with self._lock:
            self._shutting_down = True
            for jid in list(self._running_jobs):
                ev = self._cancel_events.get(jid)
                if ev:
                    ev.set()
        deadline = time.monotonic() + max(0.0, timeout_sec)
        while time.monotonic() < deadline:
            with self._lock:
                if not self._running_jobs:
                    break
            time.sleep(0.05)
        with self._lock:
            drained = len(self._running_jobs) == 0
        try:
            self._executor.shutdown(wait=drained, cancel_futures=True)
        except Exception as exc:
            logger.warning("SpeakerJobManager executor shutdown warning: %s", exc)
        return drained

    def start_job(self, job_id: str) -> None:
        with self._lock:
            if self._shutting_down or job_id in self._running_jobs:
                return
            self._running_jobs.add(job_id)
            self._cancel_events[job_id] = threading.Event()
        self._executor.submit(self._run_safe, job_id)

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev:
                ev.set()
        with session_scope() as db:
            job = db.get(SpeakerJob, job_id)
            if not job:
                return None
            if job.state in {"PENDING", "RUNNING"}:
                job.state = "CANCELLED"
                job.current_step_message = "Đã hủy phân tích người nói."
                job.finished_at = datetime.now(timezone.utc)
            payload = _serialize_speaker_job(job)
        job_event_bus.publish(job_id, "speaker_progress", payload)
        return payload

    def _update(
        self,
        job_id: str,
        *,
        state: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        error: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        finished: bool = False,
    ) -> None:
        with session_scope() as db:
            job = db.get(SpeakerJob, job_id)
            if not job:
                return
            if state is not None:
                job.state = state
            if progress is not None:
                job.progress_percent = round(min(100.0, max(0.0, progress)), 1)
            if message is not None:
                job.current_step_message = message
            if error is not None:
                job.error_message = redact_secrets(error)
            if metrics is not None:
                job.metrics_json = json.dumps(metrics, ensure_ascii=False)
            if finished:
                job.finished_at = datetime.now(timezone.utc)
            payload = _serialize_speaker_job(job)
        job_event_bus.publish(job_id, "speaker_progress", payload)

    def _run_safe(self, job_id: str) -> None:
        t0 = time.perf_counter()
        try:
            cancel_ev = self._cancel_events.get(job_id) or threading.Event()
            with session_scope() as db:
                job = db.get(SpeakerJob, job_id)
                if not job or job.state == "CANCELLED":
                    return
                dp = db.get(DubbingProject, job.dubbing_project_id)
                if not dp:
                    raise RuntimeError("Không tìm thấy dự án lồng tiếng.")
                audio_src = resolve_project_audio_source(db, dp.project_id)
                if not audio_src:
                    raise RuntimeError("Dự án không có file âm thanh hoặc video gốc có tiếng để phân tích.")
                opts = json.loads(job.options_json or "{}")
                fresh_reset = bool(opts.get("fresh_reset", True))
                existing_anchors = {} if fresh_reset else _load_existing_anchor_embeddings(db, dp.id)
                job.state = "RUNNING"
                job.started_at = datetime.now(timezone.utc)
                dp_id = dp.id
                project_id = dp.project_id
                stream_idx = opts.get("audio_stream_index")
                threshold = float(opts.get("cluster_threshold") or DEFAULT_CLUSTER_THRESHOLD)
                auto_assign = bool(opts.get("auto_assign_voices", True))
                payload = _serialize_speaker_job(job)
            job_event_bus.publish(job_id, "speaker_progress", payload)

            with session_scope() as db:
                dp = db.get(DubbingProject, dp_id)
                sub_intervals: List[tuple[float, float]] = []
                if dp:
                    from app.models import SubtitleSegment
                    q = select(SubtitleSegment.start_seconds, SubtitleSegment.end_seconds).where(
                        SubtitleSegment.project_id == project_id
                    )
                    if dp.track_id:
                        q = q.where(SubtitleSegment.track_id == dp.track_id)
                    for s_sec, e_sec in db.execute(q.order_by(SubtitleSegment.start_seconds)).all():
                        if e_sec > s_sec:
                            sub_intervals.append((float(s_sec), float(e_sec)))

            diar = run_audio_diarization(
                source_audio_path=audio_src,
                audio_stream_index=int(stream_idx) if stream_idx is not None else None,
                existing_anchor_embeddings=existing_anchors,
                subtitle_intervals=sub_intervals,
                cluster_threshold=threshold,
                num_threads=4,
                progress_cb=lambda pct, msg: self._update(job_id, progress=pct, message=msg),
                cancel_check=cancel_ev.is_set,
            )

            self._update(job_id, progress=92.0, message="Đang lưu Speaker UUID, embedding neo và ánh xạ phụ đề...")
            with session_scope() as db:
                dp = db.get(DubbingProject, dp_id)
                if not dp:
                    raise RuntimeError("DubbingProject bị xóa khi đang phân tích.")
                if fresh_reset:
                    clear_project_speakers_for_fresh_analysis(db, dp)
                persist_stats = persist_diarization_result(db, dp, diar, auto_assign_voices=auto_assign)
                elapsed = round(time.perf_counter() - t0, 2)
                metrics = {
                    **diar["stats"],
                    **persist_stats,
                    "elapsed_sec": elapsed,
                    "audio_duration_sec": diar["duration_seconds"],
                    "rtf": round(elapsed / max(0.1, diar["duration_seconds"]), 3),
                }
                add_processing_log(
                    "SPEAKER",
                    f"Phân tích người nói xong trong {elapsed}s: {metrics['speakers_found']} speaker, "
                    f"{metrics['assigned_cues']}/{metrics['total_cues']} câu đã gán ({metrics['ambiguous_cues']} chưa rõ).",
                    "INFO",
                    project_id,
                    job_id,
                    db=db,
                )

            self._update(
                job_id,
                state="COMPLETED",
                progress=100.0,
                message=f"Hoàn tất: phát hiện {metrics['speakers_found']} người nói.",
                metrics=metrics,
                finished=True,
            )
        except InterruptedError:
            self._update(job_id, state="CANCELLED", message="Đã hủy phân tích người nói.", finished=True)
        except Exception as exc:
            err = redact_secrets(str(exc))
            logger.exception("Speaker diarization job %s failed", job_id)
            self._update(job_id, state="FAILED", error=err, message=f"Lỗi phân tích người nói: {err[:180]}", finished=True)
        finally:
            with self._lock:
                self._running_jobs.discard(job_id)


speaker_job_manager = SpeakerJobManager()
