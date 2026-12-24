"""Background DubbingJobManager coordinating Local TTS segment synthesis, sync, mix, pause/resume/cancel, and recovery."""
from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import select

from app.config import get_settings
from app.database import session_scope
from app.media.dubbing_audio import (
    build_dialogue_track_wav,
    extract_audio_for_separation,
    mix_dubbing_audio,
    sync_segment_audio,
)
from app.models import (
    DubbingJob,
    DubbingProject,
    DubbingSegment,
    DubbingSegmentState,
    DubbingSpeaker,
    MediaFile,
)
from app.services.dubbing_mode_service import (
    ensure_mode_segment_states,
    normalize_mode,
    resolve_mode_paths,
    set_mode_mixed_path,
)
from app.pipeline.events import job_event_bus
from app.providers.tts import get_tts_provider
from app.providers.tts.local_tts_manager import local_tts_manager
from app.providers.tts.voice_registry import resolve_project_dubbing_paths, resolve_voice_execution_params
from app.security.secrets import redact_secrets
from app.services.dubbing_service import (
    DEFAULT_MIX_SETTINGS,
    _voice_latent_signature,
    compute_tts_cache_key,
    serialize_dubbing_job,
    sync_subtitles_to_dubbing,
)
from app.services.log_service import add_processing_log
from app.pipeline.text_filters import CREDIT_SKIP_REASON, is_credit_or_metadata_line
from app.services.prosody_service import (
    analyze_project_prosody,
    clean_text_for_tts,
    get_emotion_db_offset,
    parse_segment_prosody,
    prosody_cache_signature,
)
from app.services.settings_service import get_app_config


class DubbingJobManager:
    """Sequential (concurrency=1) Local TTS & FFmpeg dubbing job manager."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._shutting_down = False
        self._cancel_events: Dict[str, threading.Event] = {}
        self._pause_events: Dict[str, threading.Event] = {}
        self._running_jobs: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vietdub-dubbing")

    def has_active_jobs(self) -> bool:
        with self._lock:
            return len(self._running_jobs) > 0

    def recover_interrupted_jobs(self) -> None:
        """Recover dubbing jobs & segment statuses safely after backend restart without dropping completed audio."""
        with session_scope() as db:
            active_jobs = db.scalars(
                select(DubbingJob).where(DubbingJob.state.in_(["PENDING", "RUNNING", "PROCESSING"]))
            ).all()
            for dj in active_jobs:
                dj.state = "PAUSED"
                dj.current_step_message = (
                    "Ứng dụng đã khởi động lại khi đang lồng tiếng — có thể bấm 'Tiếp tục' để chạy tiếp từ đoạn chưa xong."
                )
            stuck_segs = db.scalars(
                select(DubbingSegment).where(DubbingSegment.generation_status == "PROCESSING")
            ).all()
            for seg in stuck_segs:
                has_raw = bool(seg.audio_asset_path and Path(seg.audio_asset_path).is_file())
                seg.generation_status = "CACHED" if has_raw else "PENDING"
            stuck_states = db.scalars(
                select(DubbingSegmentState).where(DubbingSegmentState.generation_status == "PROCESSING")
            ).all()
            for st in stuck_states:
                has_raw = bool(st.audio_asset_path and Path(st.audio_asset_path).is_file())
                st.generation_status = "CACHED" if has_raw else "PENDING"

    def _get_cancel_event(self, job_id: str) -> threading.Event:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is None:
                ev = threading.Event()
                self._cancel_events[job_id] = ev
            return ev

    def _get_pause_event(self, job_id: str) -> threading.Event:
        with self._lock:
            ev = self._pause_events.get(job_id)
            if ev is None:
                ev = threading.Event()
                self._pause_events[job_id] = ev
            return ev

    def start_job(self, dubbing_job_id: str) -> None:
        if local_tts_manager.get_status().get("state") == "PAUSED":
            local_tts_manager.resume()
        with self._lock:
            if self._shutting_down:
                logging.getLogger(__name__).warning("DubbingJobManager is shutting down; ignoring job %s.", dubbing_job_id)
                return
            if dubbing_job_id in self._running_jobs:
                return
            self._running_jobs.add(dubbing_job_id)
            ce = self._cancel_events.get(dubbing_job_id)
            if ce is None:
                self._cancel_events[dubbing_job_id] = threading.Event()
            else:
                ce.clear()
            pe = self._pause_events.get(dubbing_job_id)
            if pe is None:
                self._pause_events[dubbing_job_id] = threading.Event()
            else:
                pe.clear()
        self._executor.submit(self._run_safe, dubbing_job_id)

    def ensure_ready(self) -> None:
        """Re-open the executor if lifespan restarts within the same Python process."""
        with self._lock:
            if self._shutting_down:
                self._shutting_down = False
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vietdub-dubbing")

    def shutdown(self, timeout_sec: float = 5.0) -> bool:
        """Stop accepting new dubbing jobs, pause active jobs safely, wait up to timeout, and shut down executor."""
        log = logging.getLogger(__name__)
        with self._lock:
            self._shutting_down = True
            active_ids = list(self._running_jobs)
            for jid in active_ids:
                pe = self._pause_events.get(jid)
                if pe is None:
                    pe = threading.Event()
                    self._pause_events[jid] = pe
                pe.set()
        if active_ids:
            try:
                local_tts_manager.cancel_current()
            except Exception:
                pass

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
            log.warning("DubbingJobManager shutdown timed out with %d job(s) still active: %s", len(still_running), still_running)
        try:
            self._executor.shutdown(wait=drained, cancel_futures=True)
        except Exception as exc:
            log.warning("DubbingJobManager executor shutdown warning: %s", exc)
        return drained

    def _reset_processing_states(self, dp_id: str, job_mode: str) -> None:
        """Revert any PROCESSING segment states back to PENDING so nothing stays stuck."""
        with session_scope() as db:
            rows = list(
                db.scalars(
                    select(DubbingSegmentState).where(
                        DubbingSegmentState.dubbing_project_id == dp_id,
                        DubbingSegmentState.mode == job_mode,
                        DubbingSegmentState.generation_status == "PROCESSING",
                    )
                ).all()
            )
            sub_ids = [r.subtitle_segment_id for r in rows]
            for r in rows:
                r.generation_status = "PENDING"
            if job_mode == "single_voice" and sub_ids:
                legacy_rows = list(
                    db.scalars(
                        select(DubbingSegment).where(
                            DubbingSegment.dubbing_project_id == dp_id,
                            DubbingSegment.subtitle_segment_id.in_(sub_ids),
                            DubbingSegment.generation_status == "PROCESSING",
                        )
                    ).all()
                )
                for lr in legacy_rows:
                    lr.generation_status = "PENDING"

    def pause_job(self, dubbing_job_id: str) -> Optional[Dict[str, Any]]:
        self._get_pause_event(dubbing_job_id).set()
        dp_id = None
        job_mode = "single_voice"
        with session_scope() as db:
            dj = db.get(DubbingJob, dubbing_job_id)
            if not dj:
                return None
            if dj.state in {"PENDING", "RUNNING", "PROCESSING"}:
                dj.state = "PAUSED"
                dj.current_step_message = "Đã tạm dừng tạo giọng đọc (các câu xong vẫn được giữ nguyên)."
                dp_id = dj.dubbing_project_id
                try:
                    opts = json.loads(dj.options_json or "{}")
                    job_mode = normalize_mode(opts.get("mode"), "single_voice")
                except Exception:
                    job_mode = "single_voice"
            payload = serialize_dubbing_job(dj)
        if dp_id:
            self._reset_processing_states(dp_id, job_mode)
        self._emit(dubbing_job_id, "dubbing_progress", payload)
        return payload

    def resume_job(self, dubbing_job_id: str) -> Optional[Dict[str, Any]]:
        local_tts_manager.resume()
        with session_scope() as db:
            dj = db.get(DubbingJob, dubbing_job_id)
            if not dj:
                return None
            if dj.state in {"PAUSED", "FAILED", "CANCELLED"}:
                dj.state = "PENDING"
                dj.error_message = None
                dj.current_step_message = "Đang tiếp tục các câu chưa hoàn tất..."
            payload = serialize_dubbing_job(dj)
        self._emit(dubbing_job_id, "dubbing_progress", payload)
        self.start_job(dubbing_job_id)
        return payload

    def cancel_job(self, dubbing_job_id: str) -> Optional[Dict[str, Any]]:
        self._get_cancel_event(dubbing_job_id).set()
        local_tts_manager.cancel_current()
        dp_id = None
        job_mode = "single_voice"
        with session_scope() as db:
            dj = db.get(DubbingJob, dubbing_job_id)
            if not dj:
                return None
            if dj.state in {"PENDING", "RUNNING", "PROCESSING", "PAUSED"}:
                dj.state = "CANCELLED"
                dj.current_step_message = "Đã hủy tác vụ lồng tiếng (audio đã xong vẫn được giữ trong cache)."
                dj.finished_at = datetime.now(timezone.utc)
                dp_id = dj.dubbing_project_id
                try:
                    opts = json.loads(dj.options_json or "{}")
                    job_mode = normalize_mode(opts.get("mode"), "single_voice")
                except Exception:
                    job_mode = "single_voice"
            payload = serialize_dubbing_job(dj)
        if dp_id:
            self._reset_processing_states(dp_id, job_mode)
        self._emit(dubbing_job_id, "dubbing_progress", payload)
        return payload

    def cancel_project_jobs(self, project_id: str, timeout_sec: float = 2.0) -> None:
        with session_scope() as db:
            rows = db.scalars(
                select(DubbingJob).where(
                    DubbingJob.project_id == project_id,
                    DubbingJob.state.in_(["PENDING", "RUNNING", "PROCESSING", "PAUSED"]),
                )
            ).all()
            jids = [r.id for r in rows]
        for jid in jids:
            self.cancel_job(jid)
        deadline = time.monotonic() + max(0.0, timeout_sec)
        while time.monotonic() < deadline:
            with self._lock:
                if not any(jid in self._running_jobs for jid in jids):
                    break
            time.sleep(0.05)

    def _emit(self, job_id: str, event_type: str, payload: Optional[Dict[str, Any]] = None) -> None:
        if payload is None:
            with session_scope() as db:
                dj = db.get(DubbingJob, job_id)
                if not dj:
                    return
                payload = serialize_dubbing_job(dj)
        job_event_bus.publish(job_id, event_type, payload)

    def _update_job(
        self,
        job_id: str,
        *,
        state: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        completed: Optional[int] = None,
        failed: Optional[int] = None,
        total: Optional[int] = None,
        error: Optional[str] = None,
        finished: bool = False,
    ) -> None:
        with session_scope() as db:
            dj = db.get(DubbingJob, job_id)
            if not dj:
                return
            if state is not None:
                dj.state = state
            if progress is not None:
                dj.progress_percent = round(min(100.0, max(0.0, progress)), 1)
            if message is not None:
                dj.current_step_message = message
            if completed is not None:
                dj.completed_items = completed
            if failed is not None:
                dj.failed_items = failed
            if total is not None:
                dj.total_items = total
            if error is not None:
                dj.error_message = redact_secrets(error)
            if finished:
                dj.finished_at = datetime.now(timezone.utc)
            payload = serialize_dubbing_job(dj)
        self._emit(job_id, "dubbing_progress", payload)

    def _run_safe(self, dubbing_job_id: str) -> None:
        try:
            self._run(dubbing_job_id)
        except Exception as exc:
            err = redact_secrets(str(exc))
            with session_scope() as db:
                dj = db.get(DubbingJob, dubbing_job_id)
                if dj:
                    try:
                        opts = json.loads(dj.options_json or "{}")
                        jm = normalize_mode(opts.get("mode"), "single_voice")
                    except Exception:
                        jm = "single_voice"
                    dp_id_err = dj.dubbing_project_id
                else:
                    dp_id_err = None
                    jm = "single_voice"
            if dp_id_err:
                self._reset_processing_states(dp_id_err, jm)
            self._update_job(
                dubbing_job_id,
                state="FAILED",
                message=f"Lỗi xử lý lồng tiếng: {err[:180]}",
                error=err,
                finished=True,
            )
            with session_scope() as db:
                dj = db.get(DubbingJob, dubbing_job_id)
                if dj:
                    add_processing_log("DUBBING", err, "ERROR", dj.project_id, dj.id, db=db)
        finally:
            with self._lock:
                self._running_jobs.discard(dubbing_job_id)

    def _run(self, dubbing_job_id: str) -> None:
        cancel_ev = self._get_cancel_event(dubbing_job_id)
        pause_ev = self._get_pause_event(dubbing_job_id)

        with session_scope() as db:
            dj = db.get(DubbingJob, dubbing_job_id)
            if not dj:
                return
            if dj.state in {"CANCELLED", "PAUSED"}:
                return
            dp = db.get(DubbingProject, dj.dubbing_project_id)
            if not dp:
                raise RuntimeError("Không tìm thấy dự án lồng tiếng.")
            dj.started_at = dj.started_at or datetime.now(timezone.utc)
            dj.state = "RUNNING"
            options = json.loads(dj.options_json or "{}")
            project_id = dp.project_id
            dp_id = dp.id
            job_type = dj.job_type
            job_mode = normalize_mode(options.get("mode"), dp.mode)
            sync_subtitles_to_dubbing(db, dp)
            app_cfg = get_app_config(db)

        local_cfg = app_cfg.get("local_tts") or {}
        max_auto_speed = float(local_cfg.get("max_auto_speed") or 1.25)
        default_precision = str(local_cfg.get("precision") or "int8")
        local_tts_manager.apply_settings(
            resource_profile=local_cfg.get("resource_profile"),
            cpu_threads=local_cfg.get("cpu_threads"),
            ram_pause_threshold_mb=local_cfg.get("ram_pause_threshold_mb"),
            pause_during_heavy_export=local_cfg.get("pause_during_heavy_export"),
            models_cache_dir=local_cfg.get("models_cache_dir") or None,
        )

        if job_type == "sync":
            with session_scope() as db:
                dp_sync = db.get(DubbingProject, dp_id)
                if dp_sync:
                    mix_cfg_sync = dict(DEFAULT_MIX_SETTINGS)
                    try:
                        mix_cfg_sync.update(json.loads(dp_sync.mix_settings_json or "{}"))
                    except Exception:
                        pass
                    ensure_mode_segment_states(
                        db,
                        dp_sync,
                        job_mode,
                        compute_cache_key_fn=compute_tts_cache_key,
                        voice_latent_sig_fn=_voice_latent_signature,
                        parse_prosody_fn=parse_segment_prosody,
                        prosody_sig_fn=prosody_cache_signature,
                        expressive_enabled=bool(mix_cfg_sync.get("expressive_mode", True)),
                    )
                mode_states = list(
                    db.scalars(
                        select(DubbingSegmentState).where(
                            DubbingSegmentState.dubbing_project_id == dp_id,
                            DubbingSegmentState.mode == job_mode,
                        )
                    ).all()
                )
                ready_count = sum(
                    1
                    for s in mode_states
                    if s.generation_status in {"SYNCED", "COMPLETED", "CACHED"}
                    and (
                        (s.synced_audio_path and Path(s.synced_audio_path).is_file())
                        or (s.audio_asset_path and Path(s.audio_asset_path).is_file())
                    )
                )
            if ready_count == 0:
                self._update_job(
                    dubbing_job_id,
                    state="FAILED",
                    completed=0,
                    total=0,
                    error=f"Chưa có câu lồng tiếng nào ở chế độ {'1 giọng' if job_mode == 'single_voice' else 'Đa giọng'} để hòa âm.",
                    message="Chưa có câu lồng tiếng nào ở chế độ đang chọn — vui lòng bấm tạo giọng đọc trước.",
                    finished=True,
                )
                return
            self._run_mix_stage(
                dubbing_job_id,
                dp_id,
                project_id,
                mode=job_mode,
                completed=ready_count,
                total=ready_count,
                is_mix_only=True,
            )
            return

        force_regen = bool(options.get("force_regenerate", False))
        target_seg_ids = set(options.get("segment_ids") or [])
        target_speaker_key = options.get("speaker_key")

        with session_scope() as db:
            dp_prep = db.get(DubbingProject, dp_id)
            if not dp_prep:
                return
            mix_cfg_prep = dict(DEFAULT_MIX_SETTINGS)
            try:
                mix_cfg_prep.update(json.loads(dp_prep.mix_settings_json or "{}"))
            except Exception:
                pass
            state_map = ensure_mode_segment_states(
                db,
                dp_prep,
                job_mode,
                compute_cache_key_fn=compute_tts_cache_key,
                voice_latent_sig_fn=_voice_latent_signature,
                parse_prosody_fn=parse_segment_prosody,
                prosody_sig_fn=prosody_cache_signature,
                expressive_enabled=bool(mix_cfg_prep.get("expressive_mode", True)),
            )
            all_segs = list(
                db.scalars(
                    select(DubbingSegment)
                    .where(DubbingSegment.dubbing_project_id == dp_id)
                    .order_by(DubbingSegment.segment_index)
                ).all()
            )
            todo_ids: List[str] = []
            for s in all_segs:
                st = state_map.get(s.subtitle_segment_id)
                if not (s.translated_text or "").strip():
                    if st:
                        st.generation_status = "SKIPPED"
                    continue
                if not target_seg_ids and is_credit_or_metadata_line(s.source_text, s.translated_text):
                    if st:
                        st.generation_status = "SKIPPED"
                        st.sync_warning = CREDIT_SKIP_REASON
                    continue
                if not target_seg_ids and st and st.generation_status == "SKIPPED":
                    continue
                if target_seg_ids and s.id not in target_seg_ids:
                    continue
                if target_speaker_key:
                    spk_key = (s.speaker_id or "").strip() or "default_speaker"
                    if spk_key != target_speaker_key:
                        continue
                if (
                    not force_regen
                    and st is not None
                    and st.generation_status == "SYNCED"
                    and st.synced_audio_path
                    and Path(st.synced_audio_path).is_file()
                ):
                    continue
                todo_ids.append(s.id)

            # Immediately mark queued segments so UI reflects PENDING/PROCESSING before UVR/prosody
            init_seg_status = "PROCESSING" if len(todo_ids) == 1 else "PENDING"
            for s in all_segs:
                if s.id not in todo_ids:
                    continue
                st = state_map.get(s.subtitle_segment_id)
                if st:
                    st.generation_status = init_seg_status
                    st.error_message = None
                if job_mode == "single_voice":
                    s.generation_status = init_seg_status
                    s.error_message = None

        mode_label = "1 giọng" if job_mode == "single_voice" else "Đa giọng"
        total_items = len(todo_ids)
        self._update_job(
            dubbing_job_id,
            state="RUNNING",
            total=total_items,
            completed=0,
            failed=0,
            progress=2.0,
            message=f"Chuẩn bị tạo giọng Local TTS [{mode_label}] ({total_items} câu)...",
        )

        if total_items == 0:
            with session_scope() as db:
                mode_states = list(
                    db.scalars(
                        select(DubbingSegmentState).where(
                            DubbingSegmentState.dubbing_project_id == dp_id,
                            DubbingSegmentState.mode == job_mode,
                        )
                    ).all()
                )
                ready_count = sum(
                    1
                    for s in mode_states
                    if s.generation_status in {"SYNCED", "COMPLETED", "CACHED"}
                    and (
                        (s.synced_audio_path and Path(s.synced_audio_path).is_file())
                        or (s.audio_asset_path and Path(s.audio_asset_path).is_file())
                    )
                )
            if ready_count == 0:
                self._update_job(
                    dubbing_job_id,
                    state="FAILED",
                    completed=0,
                    total=0,
                    error="Chưa có câu thoại tiếng Việt hợp lệ để lồng tiếng.",
                    message="Chưa có câu thoại tiếng Việt hợp lệ để lồng tiếng.",
                    finished=True,
                )
                return
            self._run_mix_stage(dubbing_job_id, dp_id, project_id, mode=job_mode, completed=ready_count, total=ready_count)
            return

        proj_paths = resolve_mode_paths(project_id, job_mode)
        settings = get_settings()

        # Stage 1: Separate vocals vs instrumental/SFX cleanly via cached UVR ONNX (if source_mode != tts_only)
        with session_scope() as db:
            dp = db.get(DubbingProject, dp_id)
            media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
            mix_cfg = dict(DEFAULT_MIX_SETTINGS)
            try:
                mix_cfg.update(json.loads((dp.mix_settings_json if dp else "{}") or "{}"))
            except Exception:
                pass
            src_video = Path(media.stored_path) if (media and media.stored_path and Path(media.stored_path).is_file()) else None
            has_src_audio = bool(media and media.has_audio and src_video is not None)
            existing_inst = Path(dp.separated_bg_path) if (dp and dp.separated_bg_path and Path(dp.separated_bg_path).is_file()) else None
            existing_voc = Path(dp.separated_vocals_path) if (dp and dp.separated_vocals_path and Path(dp.separated_vocals_path).is_file()) else None
            expressive_on = bool(mix_cfg.get("expressive_mode", True))
            source_mode = str(mix_cfg.get("source_mode") or "vocal_removed_bg")
            selected_stream = mix_cfg.get("selected_audio_stream")

        stems_dir = proj_paths["stems"]
        inst_wav = stems_dir / "instrumental.wav"
        voc_wav = stems_dir / "vocals.wav"
        extracted_src_wav = stems_dir / "source_44k.wav"

        if has_src_audio and (source_mode == "vocal_removed_bg" or expressive_on) and (existing_inst is None or existing_voc is None):
            if cancel_ev.is_set():
                self._update_job(dubbing_job_id, state="CANCELLED", message="Đã hủy theo yêu cầu.", finished=True)
                return
            self._update_job(
                dubbing_job_id,
                progress=3.0,
                message="Đang tách giọng nói gốc khỏi nhạc nền & hiệu ứng (AI UVR)...",
            )
            try:
                extract_audio_for_separation(
                    src_video,
                    extracted_src_wav,
                    selected_audio_stream=int(selected_stream) if selected_stream is not None else None,
                )
                sep_res = local_tts_manager.separate_audio_stems(
                    task_id=f"{dubbing_job_id}:uvr",
                    input_wav_path=extracted_src_wav,
                    instrumental_out_path=inst_wav,
                    vocals_out_path=voc_wav,
                )
                with session_scope() as db:
                    dp = db.get(DubbingProject, dp_id)
                    if dp and inst_wav.is_file() and voc_wav.is_file():
                        dp.separated_bg_path = str(inst_wav)
                        dp.separated_vocals_path = str(voc_wav)
                        dp.separation_mode = "uvr_mdx_inst_hq3"
                        dp.separation_quality_note = (
                            f"Đã tách giọng gốc sạch khỏi nhạc nền & SFX bằng AI UVR ({sep_res.get('uvr_seconds', 0)}s CPU)."
                        )
                        existing_inst = inst_wav
                        existing_voc = voc_wav
            except Exception as uvr_exc:
                with session_scope() as db:
                    dp = db.get(DubbingProject, dp_id)
                    if dp:
                        dp.separation_quality_note = f"Dùng lọc giọng FFmpeg dự phòng (UVR bỏ qua: {redact_secrets(str(uvr_exc))[:140]})"

        # Stage 2: Expressive Prosody & Emotion matching original vocal performance
        # On single-segment retry, keep existing prosody so retry starts synthesizing immediately
        is_single_retry = bool(target_seg_ids and len(todo_ids) == 1)
        if expressive_on:
            if not is_single_retry:
                self._update_job(
                    dubbing_job_id,
                    progress=4.5,
                    message="Đang phân tích ngữ điệu, cảm xúc & nhịp ngắt câu từ âm thanh gốc...",
                )
            if has_src_audio and not extracted_src_wav.is_file() and existing_voc is None and src_video is not None and not is_single_retry:
                try:
                    extract_audio_for_separation(
                        src_video,
                        extracted_src_wav,
                        selected_audio_stream=int(selected_stream) if selected_stream is not None else None,
                    )
                except Exception:
                    pass
            with session_scope() as db:
                dp = db.get(DubbingProject, dp_id)
                seg_rows = [
                    db.get(DubbingSegment, sid)
                    for sid in todo_ids
                ]
                seg_inputs: List[Dict[str, Any]] = []
                for seg in seg_rows:
                    if not seg or not dp:
                        continue
                    cur_p = parse_segment_prosody(seg.prosody_json, seg.translated_text) if seg.prosody_json else None
                    if seg.prosody_json and (not force_regen or is_single_retry):
                        continue
                    if cur_p and cur_p.get("custom_spoken"):
                        continue
                    seg_inputs.append(
                        {
                            "id": seg.id,
                            "start_ms": seg.start_ms,
                            "end_ms": seg.end_ms,
                            "source_text": seg.source_text,
                            "translated_text": seg.translated_text,
                        }
                    )
                if seg_inputs and dp:
                    analyzed = analyze_project_prosody(
                        db,
                        segments=seg_inputs,
                        vocals_wav_path=existing_voc,
                        source_wav_path=extracted_src_wav if extracted_src_wav.is_file() else None,
                        temp_dir=settings.temp_dir / f"prosody_{dp_id}",
                        use_gemini=True,
                    )
                    for seg in seg_rows:
                        if not seg or seg.id not in analyzed:
                            continue
                        pdata = analyzed[seg.id]
                        seg.prosody_json = json.dumps(pdata, ensure_ascii=False)
                        st_row = db.scalar(
                            select(DubbingSegmentState).where(
                                DubbingSegmentState.dubbing_project_id == dp_id,
                                DubbingSegmentState.subtitle_segment_id == seg.subtitle_segment_id,
                                DubbingSegmentState.mode == job_mode,
                            )
                        )
                        target_voice = st_row.voice_id if st_row else seg.voice_id
                        target_prov = st_row.provider if st_row else seg.provider
                        target_mod = st_row.model_id if st_row else seg.model_id
                        target_style = st_row.style if st_row else seg.style
                        target_rate = st_row.playback_rate if st_row else seg.playback_rate
                        p_sig = prosody_cache_signature(pdata, expressive_enabled=True)
                        ck = compute_tts_cache_key(
                            text=seg.translated_text,
                            provider_id=target_prov,
                            model_id=target_mod,
                            voice_id=target_voice,
                            language=dp.language_code,
                            style=str(pdata.get("style") or target_style),
                            speed=target_rate,
                            latent_sig=_voice_latent_signature(db, target_voice),
                            spoken_text=str(pdata.get("spoken_text") or seg.translated_text),
                            prosody_sig=p_sig,
                        )
                        cached_candidate = proj_paths["cache"] / f"{ck}.wav"
                        if st_row:
                            st_row.cache_key = ck
                            if not force_regen and cached_candidate.is_file() and cached_candidate.stat().st_size > 44:
                                st_row.audio_asset_path = str(cached_candidate)
                        if job_mode == "single_voice":
                            seg.cache_key = ck
                            if not force_regen and cached_candidate.is_file() and cached_candidate.stat().st_size > 44:
                                seg.audio_asset_path = str(cached_candidate)

        extracted_src_wav.unlink(missing_ok=True)

        completed_count = 0
        failed_count = 0
        halted_speakers: set[str] = set()
        first_error: Optional[str] = None

        for idx, seg_id in enumerate(todo_ids):
            if cancel_ev.is_set():
                self._reset_processing_states(dp_id, job_mode)
                self._update_job(
                    dubbing_job_id,
                    state="CANCELLED",
                    completed=completed_count,
                    failed=failed_count,
                    message="Đã hủy tác vụ lồng tiếng theo yêu cầu.",
                    finished=True,
                )
                return
            if pause_ev.is_set():
                self._reset_processing_states(dp_id, job_mode)
                self._update_job(
                    dubbing_job_id,
                    state="PAUSED",
                    completed=completed_count,
                    failed=failed_count,
                    message=f"Đã tạm dừng tại {completed_count}/{total_items} câu.",
                )
                return

            with session_scope() as db:
                seg = db.get(DubbingSegment, seg_id)
                dp = db.get(DubbingProject, dp_id)
                if not seg or not dp:
                    continue
                seg_state = db.scalar(
                    select(DubbingSegmentState).where(
                        DubbingSegmentState.dubbing_project_id == dp_id,
                        DubbingSegmentState.subtitle_segment_id == seg.subtitle_segment_id,
                        DubbingSegmentState.mode == job_mode,
                    )
                )
                spk_key = (seg.speaker_id or "").strip() or "default_speaker"
                if spk_key in halted_speakers:
                    halt_msg = f"Đã dừng nhân vật '{spk_key}' do lỗi engine trước đó (không tự đổi giọng)."
                    if seg_state:
                        seg_state.generation_status = "FAILED"
                        seg_state.error_message = halt_msg
                    if job_mode == "single_voice":
                        seg.generation_status = "FAILED"
                        seg.error_message = halt_msg
                    failed_count += 1
                    continue

                # Determine next segment start for overlap warning accuracy
                next_seg = db.scalar(
                    select(DubbingSegment)
                    .where(
                        DubbingSegment.dubbing_project_id == dp_id,
                        DubbingSegment.segment_index > seg.segment_index,
                    )
                    .order_by(DubbingSegment.segment_index)
                )
                next_start_ms = next_seg.start_ms if next_seg else None

                if seg_state:
                    seg_state.generation_status = "PROCESSING"
                    seg_state.error_message = None
                if job_mode == "single_voice":
                    seg.generation_status = "PROCESSING"
                    seg.error_message = None
                mix_cfg_seg = dict(DEFAULT_MIX_SETTINGS)
                try:
                    mix_cfg_seg.update(json.loads(dp.mix_settings_json or "{}"))
                except Exception:
                    pass
                expressive_seg = bool(mix_cfg_seg.get("expressive_mode", True))
                prosody_seg = parse_segment_prosody(seg.prosody_json, seg.translated_text) if expressive_seg else {}
                raw_speak = (
                    str(prosody_seg.get("spoken_text") or seg.translated_text)
                    if expressive_seg
                    else seg.translated_text
                )
                text_to_speak = clean_text_for_tts(raw_speak) or seg.translated_text
                prov_id = seg_state.provider if seg_state else seg.provider
                voice_id = seg_state.voice_id if seg_state else seg.voice_id
                style = str(prosody_seg.get("style") or (seg_state.style if seg_state else seg.style)) if expressive_seg else (seg_state.style if seg_state else seg.style)
                cache_key = (seg_state.cache_key if seg_state else seg.cache_key) or f"seg_{seg.id}"
                start_ms = seg.start_ms
                end_ms = seg.end_ms
                rate_locked = seg_state.rate_locked if seg_state else seg.rate_locked
                # IMPORTANT: Never compound a previous auto-adjusted playback_rate with delivery_rate!
                base_rate = (
                    float(seg_state.playback_rate if seg_state else seg.playback_rate)
                    if rate_locked
                    else float(dp.default_speech_rate or 1.0)
                )
                pitch_semitones = float(prosody_seg.get("pitch_semitones", 0.0)) if expressive_seg else 0.0
                delivery_rate = float(prosody_seg.get("delivery_rate", 1.0)) if (expressive_seg and not rate_locked) else 1.0
                lang = dp.language_code or "vi"
                eff_mod_id = seg_state.model_id if seg_state else seg.model_id
                precision = "fp32" if ("fp32" in (eff_mod_id or "")) else default_precision

                voice_exec = resolve_voice_execution_params(
                    db,
                    provider_id=prov_id,
                    voice_id=voice_id,
                    project_id=project_id,
                )

            pct = 5.0 + ((idx / max(1, total_items)) * 85.0)
            emo_tag = prosody_seg.get("emotion_vi") if expressive_seg else ""
            emo_suffix = f" · {emo_tag}" if emo_tag else ""
            self._update_job(
                dubbing_job_id,
                progress=pct,
                completed=completed_count,
                failed=failed_count,
                message=f"Đang xử lý câu #{idx + 1}/{total_items} ({prov_id} · {voice_id}{emo_suffix})...",
            )

            cache_wav = proj_paths["cache"] / f"{cache_key}.wav"
            synced_wav = proj_paths["segments"] / f"synced_{seg_id}.wav"

            used_cache = (not force_regen) and cache_wav.is_file() and cache_wav.stat().st_size > 44
            synth_ok = False
            synth_err: Optional[str] = None

            if used_cache:
                synth_ok = True
            else:
                try:
                    prov = get_tts_provider(voice_exec["provider_id"])
                    res = prov.synthesize(
                        text_to_speak,
                        cache_wav,
                        voice_id=voice_exec["voice_id"],
                        reference_audio_path=voice_exec.get("reference_audio_path"),
                        language=lang,
                        speed=base_rate,
                        style=style,
                        precision=precision,
                        extra_params={
                            "task_id": f"{dubbing_job_id}:{seg_id}",
                            "latent_path": voice_exec.get("latent_path"),
                            "prosody": prosody_seg if expressive_seg else {},
                        },
                    )
                    if res.ok and cache_wav.is_file():
                        synth_ok = True
                    else:
                        synth_err = res.error.message if res.error else "Local TTS tổng hợp thất bại."
                except Exception as exc:
                    synth_err = str(exc)

            if not synth_ok:
                failed_count += 1
                if first_error is None:
                    first_error = synth_err
                # Pause this speaker cleanly rather than silently switching voices!
                halted_speakers.add(spk_key)
                with session_scope() as db:
                    seg = db.get(DubbingSegment, seg_id)
                    if seg:
                        st_err = db.scalar(
                            select(DubbingSegmentState).where(
                                DubbingSegmentState.dubbing_project_id == dp_id,
                                DubbingSegmentState.subtitle_segment_id == seg.subtitle_segment_id,
                                DubbingSegmentState.mode == job_mode,
                            )
                        )
                        err_txt = redact_secrets(synth_err or "Tổng hợp audio thất bại.")
                        if st_err:
                            st_err.generation_status = "FAILED"
                            st_err.error_message = err_txt
                        if job_mode == "single_voice":
                            seg.generation_status = "FAILED"
                            seg.error_message = err_txt
                    spk_row = db.scalar(
                        select(DubbingSpeaker).where(
                            DubbingSpeaker.dubbing_project_id == dp_id,
                            DubbingSpeaker.speaker_key == spk_key,
                        )
                    )
                    if spk_row:
                        spk_row.voice_inconsistency_warning = (
                            f"Engine '{prov_id}' lỗi với nhân vật '{spk_row.display_name}': {synth_err}. "
                            "Hệ thống đã dừng nhân vật này để giữ giọng nhất quán — hãy kiểm tra/sửa engine hoặc chọn giọng thay thế."
                        )
                # Stop job immediately on RAM pressure pause
                if "RAM" in (synth_err or "") or local_tts_manager.get_status().get("state") == "PAUSED":
                    self._update_job(
                        dubbing_job_id,
                        state="PAUSED",
                        completed=completed_count,
                        failed=failed_count,
                        error=synth_err,
                        message=synth_err or "Tạm dừng do bộ nhớ/worker.",
                    )
                    return
                continue

            # Synchronize audio to subtitle window (ffprobe + <=1.25x formant-preserved rubberband + prosody)
            try:
                eff_req_rate = max(0.75, min(max_auto_speed, base_rate * delivery_rate))
                sync_meta = sync_segment_audio(
                    cache_wav,
                    synced_wav,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    next_start_ms=next_start_ms,
                    requested_rate=eff_req_rate,
                    pitch_semitones=pitch_semitones,
                    max_auto_speed=max_auto_speed,
                    rate_locked=rate_locked,
                )
                with session_scope() as db:
                    seg = db.get(DubbingSegment, seg_id)
                    if seg:
                        st_ok = db.scalar(
                            select(DubbingSegmentState).where(
                                DubbingSegmentState.dubbing_project_id == dp_id,
                                DubbingSegmentState.subtitle_segment_id == seg.subtitle_segment_id,
                                DubbingSegmentState.mode == job_mode,
                            )
                        )
                        if st_ok:
                            st_ok.audio_asset_path = str(cache_wav)
                            st_ok.synced_audio_path = str(synced_wav)
                            st_ok.audio_duration_ms = int(sync_meta["audio_duration_ms"])
                            st_ok.effective_start_ms = int(sync_meta["effective_start_ms"])
                            st_ok.effective_end_ms = int(sync_meta["effective_end_ms"])
                            st_ok.playback_rate = float(sync_meta["playback_rate"])
                            st_ok.sync_warning = sync_meta.get("sync_warning")
                            st_ok.generation_status = "SYNCED"
                            st_ok.error_message = None
                        if job_mode == "single_voice":
                            seg.audio_asset_path = str(cache_wav)
                            seg.synced_audio_path = str(synced_wav)
                            seg.audio_duration_ms = int(sync_meta["audio_duration_ms"])
                            seg.effective_start_ms = int(sync_meta["effective_start_ms"])
                            seg.effective_end_ms = int(sync_meta["effective_end_ms"])
                            seg.playback_rate = float(sync_meta["playback_rate"])
                            seg.sync_warning = sync_meta.get("sync_warning")
                            seg.generation_status = "SYNCED"
                            seg.error_message = None
                completed_count += 1
            except Exception as exc:
                failed_count += 1
                if first_error is None:
                    first_error = str(exc)
                with session_scope() as db:
                    seg = db.get(DubbingSegment, seg_id)
                    if seg:
                        st_f = db.scalar(
                            select(DubbingSegmentState).where(
                                DubbingSegmentState.dubbing_project_id == dp_id,
                                DubbingSegmentState.subtitle_segment_id == seg.subtitle_segment_id,
                                DubbingSegmentState.mode == job_mode,
                            )
                        )
                        if st_f:
                            st_f.audio_asset_path = str(cache_wav)
                            st_f.generation_status = "FAILED"
                            st_f.error_message = redact_secrets(str(exc))
                        if job_mode == "single_voice":
                            seg.audio_asset_path = str(cache_wav)
                            seg.generation_status = "FAILED"
                            seg.error_message = redact_secrets(str(exc))

        if failed_count > 0:
            # Rule Section 13: NEVER mark job COMPLETED when failed segments remain
            self._run_mix_stage_best_effort(dp_id, project_id, mode=job_mode)
            self._update_job(
                dubbing_job_id,
                state="FAILED",
                progress=round(5.0 + (completed_count / max(1, total_items)) * 85.0, 1),
                completed=completed_count,
                failed=failed_count,
                error=first_error or f"{failed_count} câu tạo audio thất bại.",
                message=f"Hoàn tất {completed_count}/{total_items} câu [{mode_label}], còn {failed_count} câu lỗi (không đánh dấu hoàn thành).",
                finished=True,
            )
            return

        self._run_mix_stage(dubbing_job_id, dp_id, project_id, mode=job_mode, completed=completed_count, total=total_items)

    def _run_mix_stage_best_effort(self, dp_id: str, project_id: str, *, mode: str = "single_voice") -> None:
        try:
            self._mix_internal(dp_id, project_id, mode=mode)
        except Exception:
            pass

    def _run_mix_stage(
        self,
        dubbing_job_id: str,
        dp_id: str,
        project_id: str,
        *,
        mode: str = "single_voice",
        completed: int = 0,
        total: int = 0,
        is_mix_only: bool = False,
    ) -> None:
        mode_label = "1 giọng" if mode == "single_voice" else "Đa giọng"
        self._update_job(
            dubbing_job_id,
            progress=92.0,
            completed=completed,
            total=total,
            message=f"Đang đồng bộ timeline và hòa âm FFmpeg [{mode_label}] (Dialogue Ducking + Limiter)...",
        )
        mixed_path = self._mix_internal(dp_id, project_id, mode=mode)
        done_msg = (
            f"Đã hòa âm xong {completed} câu lồng tiếng [{mode_label}] với nhạc nền & hiệu ứng!"
            if is_mix_only
            else f"Tạo giọng Local TTS [{mode_label}] và trộn audio hoàn tất!"
        )
        self._update_job(
            dubbing_job_id,
            state="COMPLETED",
            progress=100.0,
            completed=completed,
            failed=0,
            total=total,
            message=done_msg,
            finished=True,
        )
        with session_scope() as db:
            dj = db.get(DubbingJob, dubbing_job_id)
            if dj:
                dj.output_path = str(mixed_path)
            dp = db.get(DubbingProject, dp_id)
            if dp:
                dp.status = "READY"

    def _mix_internal(self, dp_id: str, project_id: str, *, mode: Optional[str] = None) -> Path:
        settings = get_settings()
        with session_scope() as db:
            dp = db.get(DubbingProject, dp_id)
            if not dp:
                raise RuntimeError("Không tìm thấy DubbingProject.")
            active_mode = normalize_mode(mode, dp.mode)
            proj_paths = resolve_mode_paths(project_id, active_mode)
            media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
            segs = list(
                db.scalars(
                    select(DubbingSegment)
                    .where(DubbingSegment.dubbing_project_id == dp_id)
                    .order_by(DubbingSegment.segment_index)
                ).all()
            )
            state_by_sub: Dict[str, DubbingSegmentState] = {
                st.subtitle_segment_id: st
                for st in db.scalars(
                    select(DubbingSegmentState).where(
                        DubbingSegmentState.dubbing_project_id == dp_id,
                        DubbingSegmentState.mode == active_mode,
                    )
                ).all()
            }
            mix_cfg = dict(DEFAULT_MIX_SETTINGS)
            try:
                mix_cfg.update(json.loads(dp.mix_settings_json or "{}"))
            except Exception:
                pass
            expressive_mix = bool(mix_cfg.get("expressive_mode", True))
            inst_stem = Path(dp.separated_bg_path) if (dp.separated_bg_path and Path(dp.separated_bg_path).is_file()) else None
            src_video = Path(media.stored_path) if (media and media.stored_path and Path(media.stored_path).is_file()) else None
            total_ms = int(round((media.duration_seconds if media and media.duration_seconds > 0 else 10.0) * 1000.0))
            if segs:
                max_end = max(
                    ((state_by_sub[s.subtitle_segment_id].effective_end_ms if s.subtitle_segment_id in state_by_sub else None) or s.end_ms or 0)
                    + ((state_by_sub[s.subtitle_segment_id].offset_ms if s.subtitle_segment_id in state_by_sub else None) or s.offset_ms or 0)
                    for s in segs
                )
                total_ms = max(total_ms, max_end + 500)

            items: List[Dict[str, Any]] = []
            prev_mix_end_ms = 0
            for s in segs:
                st = state_by_sub.get(s.subtitle_segment_id)
                if st is None:
                    continue
                wav_cand = None
                if st.synced_audio_path and Path(st.synced_audio_path).is_file():
                    wav_cand = Path(st.synced_audio_path)
                elif st.audio_asset_path and Path(st.audio_asset_path).is_file():
                    wav_cand = Path(st.audio_asset_path)
                if wav_cand and st.generation_status in {"SYNCED", "COMPLETED", "CACHED"}:
                    seg_start_ms = max(0, int(s.start_ms) + int(st.offset_ms or 0))
                    # Avoid simultaneous overlapping speech when prior segment ran slightly long
                    if prev_mix_end_ms > seg_start_ms and (prev_mix_end_ms - seg_start_ms) <= 1500:
                        seg_start_ms = prev_mix_end_ms + 60
                    dur_ms = int(st.audio_duration_ms or 0)
                    if dur_ms <= 0:
                        try:
                            dur_ms = int(measure_audio_info(wav_cand)["duration_ms"])
                        except Exception:
                            dur_ms = 500
                    prev_mix_end_ms = seg_start_ms + dur_ms
                    total_ms = max(total_ms, prev_mix_end_ms + 300)
                    p_mix = parse_segment_prosody(s.prosody_json, s.translated_text) if expressive_mix else {}
                    emo_db = get_emotion_db_offset(p_mix) if expressive_mix else 0.0
                    items.append(
                        {
                            "path": str(wav_cand),
                            "start_ms": seg_start_ms,
                            "volume": max(0.0, min(2.5, float(st.volume or 1.0))),
                            "emotion_db": emo_db,
                        }
                    )

        dialogue_wav = proj_paths["dialogue_wav"]
        mixed_m4a = proj_paths["mixed_m4a"]
        mixed_tmp = mixed_m4a.with_suffix(".tmp.m4a")
        try:
            build_dialogue_track_wav(
                items,
                dialogue_wav,
                total_duration_ms=total_ms,
                temp_dir=settings.temp_dir / f"dub_{dp_id}_{active_mode}",
            )
            mix_dubbing_audio(
                source_video_path=src_video,
                dialogue_wav=dialogue_wav,
                mixed_out_wav=mixed_tmp,
                mix_settings=mix_cfg,
                total_duration_ms=total_ms,
                instrumental_wav_path=inst_stem,
            )
            # Replace previous mix atomically so each mode keeps strictly 1 mixed file
            if mixed_tmp.is_file():
                mixed_tmp.replace(mixed_m4a)
            # Remove obsolete legacy mixed_preview files if present
            exports_dir = mixed_m4a.parent
            for legacy_name in ("mixed_preview.m4a", "mixed_preview.wav"):
                legacy_p = exports_dir / legacy_name
                if legacy_p.is_file():
                    legacy_p.unlink(missing_ok=True)
        finally:
            dialogue_wav.unlink(missing_ok=True)
            mixed_tmp.unlink(missing_ok=True)
        with session_scope() as db:
            dp = db.get(DubbingProject, dp_id)
            if dp:
                set_mode_mixed_path(dp, active_mode, mixed_m4a)
        return mixed_m4a


dubbing_job_manager = DubbingJobManager()
