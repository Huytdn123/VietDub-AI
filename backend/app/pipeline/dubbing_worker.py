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
    DubbingSpeaker,
    MediaFile,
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
from app.services.prosody_service import (
    analyze_project_prosody,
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

    def pause_job(self, dubbing_job_id: str) -> Optional[Dict[str, Any]]:
        self._get_pause_event(dubbing_job_id).set()
        with session_scope() as db:
            dj = db.get(DubbingJob, dubbing_job_id)
            if not dj:
                return None
            if dj.state in {"PENDING", "RUNNING", "PROCESSING"}:
                dj.state = "PAUSED"
                dj.current_step_message = "Đã tạm dừng tạo giọng đọc (các câu xong vẫn được giữ nguyên)."
            payload = serialize_dubbing_job(dj)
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
        with session_scope() as db:
            dj = db.get(DubbingJob, dubbing_job_id)
            if not dj:
                return None
            if dj.state in {"PENDING", "RUNNING", "PROCESSING", "PAUSED"}:
                dj.state = "CANCELLED"
                dj.current_step_message = "Đã hủy tác vụ lồng tiếng (audio đã xong vẫn được giữ trong cache)."
                dj.finished_at = datetime.now(timezone.utc)
            payload = serialize_dubbing_job(dj)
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
                all_segs = list(
                    db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp_id)).all()
                )
                ready_count = sum(
                    1
                    for s in all_segs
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
                    error="Chưa có câu lồng tiếng nào được tạo để hòa âm.",
                    message="Chưa có câu lồng tiếng nào — vui lòng chạy Bước 2 tạo giọng đọc trước.",
                    finished=True,
                )
                return
            self._run_mix_stage(
                dubbing_job_id,
                dp_id,
                project_id,
                completed=ready_count,
                total=ready_count,
                is_mix_only=True,
            )
            return

        force_regen = bool(options.get("force_regenerate", False))
        target_seg_ids = set(options.get("segment_ids") or [])
        target_speaker_key = options.get("speaker_key")

        with session_scope() as db:
            all_segs = list(
                db.scalars(
                    select(DubbingSegment)
                    .where(DubbingSegment.dubbing_project_id == dp_id)
                    .order_by(DubbingSegment.segment_index)
                ).all()
            )
            todo_ids: List[str] = []
            for s in all_segs:
                if not (s.translated_text or "").strip():
                    s.generation_status = "SKIPPED"
                    continue
                if not target_seg_ids and s.generation_status == "SKIPPED":
                    continue
                if target_seg_ids and s.id not in target_seg_ids:
                    continue
                if target_speaker_key:
                    spk_key = (s.speaker_id or "").strip() or "default_speaker"
                    if spk_key != target_speaker_key:
                        continue
                if not force_regen and s.generation_status == "SYNCED" and s.synced_audio_path and Path(s.synced_audio_path).is_file():
                    continue
                todo_ids.append(s.id)

        total_items = len(todo_ids)
        self._update_job(
            dubbing_job_id,
            state="RUNNING",
            total=total_items,
            completed=0,
            failed=0,
            progress=2.0,
            message=f"Chuẩn bị tạo giọng Local TTS ({total_items} câu)...",
        )

        if total_items == 0:
            with session_scope() as db:
                all_segs = list(
                    db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp_id)).all()
                )
                ready_count = sum(
                    1
                    for s in all_segs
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
            self._run_mix_stage(dubbing_job_id, dp_id, project_id, completed=ready_count, total=ready_count)
            return

        proj_paths = resolve_project_dubbing_paths(project_id)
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
        if expressive_on:
            self._update_job(
                dubbing_job_id,
                progress=4.5,
                message="Đang phân tích ngữ điệu, cảm xúc & nhịp ngắt câu từ âm thanh gốc...",
            )
            if has_src_audio and not extracted_src_wav.is_file() and existing_voc is None and src_video is not None:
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
                    if seg.prosody_json and not force_regen:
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
                        p_sig = prosody_cache_signature(pdata, expressive_enabled=True)
                        ck = compute_tts_cache_key(
                            text=seg.translated_text,
                            provider_id=seg.provider,
                            model_id=seg.model_id,
                            voice_id=seg.voice_id,
                            language=dp.language_code,
                            style=str(pdata.get("style") or seg.style),
                            speed=seg.playback_rate,
                            latent_sig=_voice_latent_signature(db, seg.voice_id),
                            spoken_text=str(pdata.get("spoken_text") or seg.translated_text),
                            prosody_sig=p_sig,
                        )
                        seg.cache_key = ck
                        cached_candidate = proj_paths["cache"] / f"{ck}.wav"
                        if not force_regen and cached_candidate.is_file() and cached_candidate.stat().st_size > 44:
                            seg.audio_asset_path = str(cached_candidate)

        extracted_src_wav.unlink(missing_ok=True)

        completed_count = 0
        failed_count = 0
        halted_speakers: set[str] = set()
        first_error: Optional[str] = None

        for idx, seg_id in enumerate(todo_ids):
            if cancel_ev.is_set():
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
                spk_key = (seg.speaker_id or "").strip() or "default_speaker"
                if spk_key in halted_speakers:
                    seg.generation_status = "FAILED"
                    seg.error_message = f"Đã dừng nhân vật '{spk_key}' do lỗi engine trước đó (không tự đổi giọng)."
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

                seg.generation_status = "PROCESSING"
                seg.error_message = None
                mix_cfg_seg = dict(DEFAULT_MIX_SETTINGS)
                try:
                    mix_cfg_seg.update(json.loads(dp.mix_settings_json or "{}"))
                except Exception:
                    pass
                expressive_seg = bool(mix_cfg_seg.get("expressive_mode", True))
                prosody_seg = parse_segment_prosody(seg.prosody_json, seg.translated_text) if expressive_seg else {}
                text_to_speak = (
                    str(prosody_seg.get("spoken_text") or seg.translated_text)
                    if expressive_seg
                    else seg.translated_text
                )
                prov_id = seg.provider
                voice_id = seg.voice_id
                style = str(prosody_seg.get("style") or seg.style) if expressive_seg else seg.style
                cache_key = seg.cache_key or f"seg_{seg.id}"
                start_ms = seg.start_ms
                end_ms = seg.end_ms
                rate_locked = seg.rate_locked
                playback_rate = seg.playback_rate
                pitch_semitones = float(prosody_seg.get("pitch_semitones", 0.0)) if expressive_seg else 0.0
                delivery_rate = float(prosody_seg.get("delivery_rate", 1.0)) if (expressive_seg and not rate_locked) else 1.0
                lang = dp.language_code or "vi"
                precision = "fp32" if ("fp32" in (seg.model_id or "")) else default_precision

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
                        speed=playback_rate,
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
                        seg.generation_status = "FAILED"
                        seg.error_message = redact_secrets(synth_err or "Tổng hợp audio thất bại.")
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
                eff_req_rate = max(0.75, min(1.5, playback_rate * delivery_rate))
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
                        seg.audio_asset_path = str(cache_wav)
                        seg.generation_status = "FAILED"
                        seg.error_message = redact_secrets(str(exc))

        if failed_count > 0:
            # Rule Section 13: NEVER mark job COMPLETED when failed segments remain
            self._run_mix_stage_best_effort(dp_id, project_id)
            self._update_job(
                dubbing_job_id,
                state="FAILED",
                progress=round(5.0 + (completed_count / max(1, total_items)) * 85.0, 1),
                completed=completed_count,
                failed=failed_count,
                error=first_error or f"{failed_count} câu tạo audio thất bại.",
                message=f"Hoàn tất {completed_count}/{total_items} câu, còn {failed_count} câu lỗi (không đánh dấu hoàn thành).",
                finished=True,
            )
            return

        self._run_mix_stage(dubbing_job_id, dp_id, project_id, completed=completed_count, total=total_items)

    def _run_mix_stage_best_effort(self, dp_id: str, project_id: str) -> None:
        try:
            self._mix_internal(dp_id, project_id)
        except Exception:
            pass

    def _run_mix_stage(
        self,
        dubbing_job_id: str,
        dp_id: str,
        project_id: str,
        *,
        completed: int = 0,
        total: int = 0,
        is_mix_only: bool = False,
    ) -> None:
        self._update_job(
            dubbing_job_id,
            progress=92.0,
            completed=completed,
            total=total,
            message="Đang đồng bộ timeline và hòa âm audio FFmpeg (Dialogue Ducking + Limiter)...",
        )
        mixed_path = self._mix_internal(dp_id, project_id)
        done_msg = (
            f"Đã hòa âm xong {completed} câu lồng tiếng với nhạc nền & hiệu ứng!"
            if is_mix_only
            else "Tạo giọng Local TTS và trộn audio hoàn tất!"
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

    def _mix_internal(self, dp_id: str, project_id: str) -> Path:
        proj_paths = resolve_project_dubbing_paths(project_id)
        settings = get_settings()
        with session_scope() as db:
            dp = db.get(DubbingProject, dp_id)
            if not dp:
                raise RuntimeError("Không tìm thấy DubbingProject.")
            media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
            segs = list(
                db.scalars(
                    select(DubbingSegment)
                    .where(DubbingSegment.dubbing_project_id == dp_id)
                    .order_by(DubbingSegment.segment_index)
                ).all()
            )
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
                max_end = max((s.effective_end_ms or s.end_ms or 0) + (s.offset_ms or 0) for s in segs)
                total_ms = max(total_ms, max_end + 500)

            items: List[Dict[str, Any]] = []
            prev_mix_end_ms = 0
            for s in segs:
                wav_cand = None
                if s.synced_audio_path and Path(s.synced_audio_path).is_file():
                    wav_cand = Path(s.synced_audio_path)
                elif s.audio_asset_path and Path(s.audio_asset_path).is_file():
                    wav_cand = Path(s.audio_asset_path)
                if wav_cand and s.generation_status in {"SYNCED", "COMPLETED", "CACHED"}:
                    seg_start_ms = max(0, int(s.start_ms) + int(s.offset_ms or 0))
                    # Avoid simultaneous overlapping speech when prior segment ran slightly long
                    if prev_mix_end_ms > seg_start_ms and (prev_mix_end_ms - seg_start_ms) <= 1500:
                        seg_start_ms = prev_mix_end_ms + 60
                    dur_ms = int(s.audio_duration_ms or 0)
                    if dur_ms <= 0:
                        try:
                            dur_ms = int(measure_audio_info(wav_cand)["duration_ms"])
                        except Exception:
                            dur_ms = 500
                    prev_mix_end_ms = seg_start_ms + dur_ms
                    total_ms = max(total_ms, prev_mix_end_ms + 300)
                    p_mix = parse_segment_prosody(s.prosody_json, s.translated_text) if expressive_mix else {}
                    e_gain = float(p_mix.get("energy_gain", 1.0)) if expressive_mix else 1.0
                    items.append(
                        {
                            "path": str(wav_cand),
                            "start_ms": seg_start_ms,
                            "volume": max(0.0, min(2.5, float(s.volume or 1.0) * e_gain)),
                        }
                    )

        dialogue_wav = proj_paths["exports"] / "dialogue_track.wav"
        mixed_m4a = proj_paths["exports"] / "mixed_preview.m4a"
        legacy_mixed_wav = proj_paths["exports"] / "mixed_preview.wav"
        try:
            build_dialogue_track_wav(
                items,
                dialogue_wav,
                total_duration_ms=total_ms,
                temp_dir=settings.temp_dir / f"dub_{dp_id}",
            )
            mix_dubbing_audio(
                source_video_path=src_video,
                dialogue_wav=dialogue_wav,
                mixed_out_wav=mixed_m4a,
                mix_settings=mix_cfg,
                total_duration_ms=total_ms,
                instrumental_wav_path=inst_stem,
            )
        finally:
            # Drop heavy temporary PCM16 dialogue track once mixed into compact AAC 192kbps M4A
            dialogue_wav.unlink(missing_ok=True)
        legacy_mixed_wav.unlink(missing_ok=True)
        with session_scope() as db:
            dp = db.get(DubbingProject, dp_id)
            if dp:
                dp.mixed_audio_path = str(mixed_m4a)
        return mixed_m4a


dubbing_job_manager = DubbingJobManager()
