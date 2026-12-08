"""Background DubbingJobManager coordinating Local TTS segment synthesis, sync, mix, pause/resume/cancel, and recovery."""
from __future__ import annotations

import json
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
    serialize_dubbing_job,
    sync_subtitles_to_dubbing,
)
from app.services.log_service import add_processing_log
from app.services.settings_service import get_app_config


class DubbingJobManager:
    """Sequential (concurrency=1) Local TTS & FFmpeg dubbing job manager."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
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
        with self._lock:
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
            self._run_mix_stage(dubbing_job_id, dp_id, project_id)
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
            self._run_mix_stage(dubbing_job_id, dp_id, project_id)
            return

        proj_paths = resolve_project_dubbing_paths(project_id)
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
                text_to_speak = seg.translated_text
                prov_id = seg.provider
                voice_id = seg.voice_id
                style = seg.style
                cache_key = seg.cache_key or f"seg_{seg.id}"
                start_ms = seg.start_ms
                end_ms = seg.end_ms
                rate_locked = seg.rate_locked
                playback_rate = seg.playback_rate
                lang = dp.language_code or "vi"
                precision = "fp32" if ("fp32" in (seg.model_id or "")) else default_precision

                voice_exec = resolve_voice_execution_params(
                    db,
                    provider_id=prov_id,
                    voice_id=voice_id,
                    project_id=project_id,
                )

            pct = 5.0 + ((idx / max(1, total_items)) * 85.0)
            self._update_job(
                dubbing_job_id,
                progress=pct,
                completed=completed_count,
                failed=failed_count,
                message=f"Đang xử lý câu #{idx + 1}/{total_items} ({prov_id} · {voice_id})...",
            )

            cache_wav = proj_paths["cache"] / f"{cache_key}.wav"
            seg_raw_wav = proj_paths["segments"] / f"raw_{seg_id}.wav"
            synced_wav = proj_paths["segments"] / f"synced_{seg_id}.wav"

            used_cache = (not force_regen) and cache_wav.is_file() and cache_wav.stat().st_size > 44
            synth_ok = False
            synth_err: Optional[str] = None

            if used_cache:
                shutil.copyfile(str(cache_wav), str(seg_raw_wav))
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
                        },
                    )
                    if res.ok and cache_wav.is_file():
                        shutil.copyfile(str(cache_wav), str(seg_raw_wav))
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

            # Synchronize audio to subtitle window (ffprobe + <=1.25x rubberband/atempo without word clipping)
            try:
                sync_meta = sync_segment_audio(
                    seg_raw_wav,
                    synced_wav,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    next_start_ms=next_start_ms,
                    requested_rate=playback_rate,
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
    ) -> None:
        self._update_job(
            dubbing_job_id,
            progress=92.0,
            completed=completed,
            total=total,
            message="Đang đồng bộ timeline và trộn audio FFmpeg (Dialogue Ducking + Limiter)...",
        )
        mixed_path = self._mix_internal(dp_id, project_id)
        self._update_job(
            dubbing_job_id,
            state="COMPLETED",
            progress=100.0,
            completed=completed,
            failed=0,
            total=total,
            message="Tạo giọng Local TTS và trộn audio hoàn tất!",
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
                    items.append(
                        {
                            "path": str(wav_cand),
                            "start_ms": seg_start_ms,
                            "volume": float(s.volume or 1.0),
                        }
                    )

        dialogue_wav = proj_paths["exports"] / "dialogue_track.wav"
        mixed_wav = proj_paths["exports"] / "mixed_preview.wav"
        build_dialogue_track_wav(
            items,
            dialogue_wav,
            total_duration_ms=total_ms,
            temp_dir=settings.temp_dir / f"dub_{dp_id}",
        )
        mix_dubbing_audio(
            source_video_path=src_video,
            dialogue_wav=dialogue_wav,
            mixed_out_wav=mixed_wav,
            mix_settings=mix_cfg,
            total_duration_ms=total_ms,
        )
        with session_scope() as db:
            dp = db.get(DubbingProject, dp_id)
            if dp:
                dp.mixed_audio_path = str(mixed_wav)
        return mixed_wav


dubbing_job_manager = DubbingJobManager()
