from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import session_scope
from app.media.ffmpeg import (
    ExportCancelledError,
    MediaProcessingError,
    burn_in_subtitles,
    mux_soft_subtitles,
    verify_exported_video,
)
from app.media.subtitle_io import extract_tight_ocr_roi_fallback, format_ass, format_srt, format_vtt, to_iso639_2_lang
from app.models import DubbingProject, ExportJob, MediaFile, Project, SubtitleSegment, SubtitleSuggestion, SubtitleTrack
from app.pipeline.text_filters import is_credit_or_metadata_line
from app.pipeline.events import job_event_bus
from app.pipeline.smart_fix import SubtitleLimits, measure_text_metrics
from app.schemas import ExportQaItem, ExportQaReportOut
from app.security.secrets import redact_secrets
from app.security.validators import ValidationError, resolve_safe_path, sanitize_filename
from app.services.log_service import add_processing_log
from app.services.settings_service import get_app_config

_FORBIDDEN_EXPORT_PREFIXES = (
    "c:\\windows",
    "c:\\program files",
    "c:\\program files (x86)",
    "c:\\programdata",
)


def resolve_safe_export_target(
    *,
    requested_dir: Optional[str],
    requested_filename: Optional[str],
    default_stem: str,
    extension: str,
    source_video_path: Path,
) -> tuple[Path, Path, str]:
    """
    Validate output directory and filename, ensuring source video is NEVER overwritten
    and forbidden OS system directories cannot be targeted.
    """
    settings = get_settings()
    settings.ensure_storage_dirs()

    if requested_dir and requested_dir.strip():
        raw_dir = requested_dir.strip()
        if "\x00" in raw_dir or ".." in Path(raw_dir).parts:
            raise ValidationError("Đường dẫn thư mục đầu ra không hợp lệ.")
        dir_path = Path(raw_dir).expanduser().resolve()
        lower_dir = str(dir_path).lower()
        if any(lower_dir.startswith(p) for p in _FORBIDDEN_EXPORT_PREFIXES):
            raise ValidationError("Không cho phép xuất file vào thư mục hệ thống Windows.")
        dir_path.mkdir(parents=True, exist_ok=True)
    else:
        dir_path = settings.exports_dir.resolve()

    safe_base = sanitize_filename(requested_filename or f"{default_stem}.{extension}", fallback=f"vietdub_export.{extension}")
    stem = Path(safe_base).stem or default_stem
    ext = f".{extension.lstrip('.')}"
    candidate = resolve_safe_path(dir_path, f"{stem}{ext}")

    # Guarantee source file is NEVER overwritten
    src_resolved = source_video_path.resolve()
    if candidate.resolve() == src_resolved or candidate.exists():
        idx = 1
        while True:
            alt = resolve_safe_path(dir_path, f"{stem}_{idx}{ext}")
            if alt.resolve() != src_resolved and not alt.exists():
                candidate = alt
                break
            idx += 1

    return dir_path, candidate, candidate.name


def build_export_qa_report(
    db: Session,
    project_id: str,
    track_id: Optional[str] = None,
    content_mode: str = "vietnamese",
) -> ExportQaReportOut:
    track = (
        db.get(SubtitleTrack, track_id)
        if track_id
        else db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True)))
    )
    if not track:
        track = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id))
    if not track:
        return ExportQaReportOut(
            can_export_cleanly=False,
            has_critical_errors=True,
            pending_suggestions_count=0,
            critical_errors_count=1,
            warnings_count=0,
            missing_translation_count=0,
            too_long_count=0,
            timestamp_issue_count=0,
            items=[
                ExportQaItem(
                    segment_id="",
                    segment_index=0,
                    severity="error",
                    category="missing_track",
                    message="Dự án chưa có track phụ đề nào để xuất.",
                )
            ],
        )

    app_cfg = get_app_config(db)
    limits = SubtitleLimits.from_app_config(app_cfg)
    segments = [
        s
        for s in db.scalars(
            select(SubtitleSegment).where(SubtitleSegment.track_id == track.id).order_by(SubtitleSegment.segment_index)
        ).all()
        if s.review_status != "skipped_credit" and not is_credit_or_metadata_line(s.original_text, s.translated_text)
    ]
    pending_count = len(
        db.scalars(
            select(SubtitleSuggestion.id).where(
                SubtitleSuggestion.track_id == track.id,
                SubtitleSuggestion.status == "pending",
            )
        ).all()
    )

    items: List[ExportQaItem] = []
    critical_errors = 0
    warnings = 0
    missing_trans = 0
    too_long = 0
    ts_issues = 0

    prev_seg: Optional[SubtitleSegment] = None
    for seg in segments:
        orig = (seg.original_text or "").strip()
        trans = (seg.translated_text or "").strip()
        dur = seg.end_seconds - seg.start_seconds

        if seg.start_seconds < 0 or seg.end_seconds <= seg.start_seconds:
            critical_errors += 1
            ts_issues += 1
            items.append(
                ExportQaItem(
                    segment_id=seg.id,
                    segment_index=seg.segment_index,
                    severity="error",
                    category="timing_issue",
                    message=f"Câu #{seg.segment_index}: Timestamp không hợp lệ ({seg.start_seconds:.2f}s -> {seg.end_seconds:.2f}s).",
                )
            )

        if prev_seg is not None:
            if seg.start_seconds < prev_seg.start_seconds:
                critical_errors += 1
                ts_issues += 1
                items.append(
                    ExportQaItem(
                        segment_id=seg.id,
                        segment_index=seg.segment_index,
                        severity="error",
                        category="out_of_order",
                        message=f"Câu #{seg.segment_index}: Sai thứ tự thời gian so với câu #{prev_seg.segment_index}.",
                    )
                )
            elif seg.start_seconds < prev_seg.end_seconds - 0.02:
                warnings += 1
                ts_issues += 1
                items.append(
                    ExportQaItem(
                        segment_id=seg.id,
                        segment_index=seg.segment_index,
                        severity="warning",
                        category="timestamp_overlap",
                        message=f"Câu #{seg.segment_index}: Thời gian chồng lấn với câu trước.",
                    )
                )

        if content_mode != "original" and orig and not trans:
            critical_errors += 1
            missing_trans += 1
            items.append(
                ExportQaItem(
                    segment_id=seg.id,
                    segment_index=seg.segment_index,
                    severity="error",
                    category="omission",
                    message=f"Câu #{seg.segment_index}: Bị thiếu bản dịch tiếng Việt.",
                )
            )
        else:
            eval_txt = orig if content_mode == "original" else trans
            if eval_txt:
                m = measure_text_metrics(eval_txt, seg.start_seconds, seg.end_seconds, limits)
                if m.too_long:
                    too_long += 1
                    warnings += 1
                    items.append(
                        ExportQaItem(
                            segment_id=seg.id,
                            segment_index=seg.segment_index,
                            severity="warning",
                            category="subtitle_too_long",
                            message=f"Câu #{seg.segment_index}: {'; '.join(m.reasons)}",
                        )
                    )
                elif dur < limits.min_duration_seconds:
                    warnings += 1
                    ts_issues += 1
                    items.append(
                        ExportQaItem(
                            segment_id=seg.id,
                            segment_index=seg.segment_index,
                            severity="warning",
                            category="timing_issue",
                            message=f"Câu #{seg.segment_index}: Thời lượng quá ngắn ({dur:.2f}s < {limits.min_duration_seconds:.1f}s).",
                        )
                    )

        prev_seg = seg

    if pending_count > 0:
        warnings += 1

    can_clean = critical_errors == 0 and warnings == 0 and pending_count == 0
    return ExportQaReportOut(
        can_export_cleanly=can_clean,
        has_critical_errors=critical_errors > 0,
        pending_suggestions_count=pending_count,
        critical_errors_count=critical_errors,
        warnings_count=warnings,
        missing_translation_count=missing_trans,
        too_long_count=too_long,
        timestamp_issue_count=ts_issues,
        items=items[:100],
    )


class ExportJobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._shutting_down = False
        self._cancel_events: Dict[str, threading.Event] = {}
        self._running: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vietdub-export")

    def has_active_exports(self) -> bool:
        with self._lock:
            return len(self._running) > 0

    def recover_interrupted_jobs(self) -> None:
        with session_scope() as db:
            rows = db.scalars(select(ExportJob).where(ExportJob.state.in_(["PENDING", "EXPORTING", "VERIFYING"]))).all()
            for ej in rows:
                ej.state = "FAILED"
                ej.error_message = "Ứng dụng đã khởi động lại khi đang xuất video — bạn có thể nhấn 'Thử lại'."
                ej.status_message = "Bị gián đoạn do khởi động lại"

    def _get_cancel_event(self, export_job_id: str) -> threading.Event:
        with self._lock:
            ev = self._cancel_events.get(export_job_id)
            if ev is None:
                ev = threading.Event()
                self._cancel_events[export_job_id] = ev
            return ev

    def start_export(self, export_job_id: str) -> None:
        with self._lock:
            if self._shutting_down:
                logging.getLogger(__name__).warning("ExportJobManager is shutting down; ignoring export %s.", export_job_id)
                return
            if export_job_id in self._running:
                return
            self._running.add(export_job_id)
            ev = self._cancel_events.get(export_job_id)
            if ev is None:
                self._cancel_events[export_job_id] = threading.Event()
            else:
                ev.clear()
        self._executor.submit(self._run_safe, export_job_id)

    def ensure_ready(self) -> None:
        """Re-open the executor if lifespan restarts within the same Python process."""
        with self._lock:
            if self._shutting_down:
                self._shutting_down = False
                self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vietdub-export")

    def shutdown(self, timeout_sec: float = 5.0) -> bool:
        """Stop accepting new exports, signal cancel on active exports, wait up to timeout, and shut down executor."""
        log = logging.getLogger(__name__)
        with self._lock:
            self._shutting_down = True
            for eid in list(self._running):
                ev = self._cancel_events.get(eid)
                if ev is None:
                    ev = threading.Event()
                    self._cancel_events[eid] = ev
                ev.set()

        deadline = time.monotonic() + max(0.0, timeout_sec)
        while time.monotonic() < deadline:
            with self._lock:
                if not self._running:
                    break
            time.sleep(0.05)

        with self._lock:
            still_running = list(self._running)

        drained = len(still_running) == 0
        if not drained:
            log.warning("ExportJobManager shutdown timed out with %d export(s) still active: %s", len(still_running), still_running)
        try:
            self._executor.shutdown(wait=drained, cancel_futures=True)
        except Exception as exc:
            log.warning("ExportJobManager executor shutdown warning: %s", exc)
        return drained

    def cancel_export(self, export_job_id: str) -> bool:
        ev = self._get_cancel_event(export_job_id)
        ev.set()
        with session_scope() as db:
            ej = db.get(ExportJob, export_job_id)
            if not ej:
                return False
            if ej.state in {"PENDING", "EXPORTING", "VERIFYING"}:
                ej.state = "CANCELLED"
                ej.status_message = "Đã hủy xuất video theo yêu cầu."
                ej.finished_at = datetime.now(timezone.utc)
        self._emit(export_job_id, "export_cancelled")
        return True

    def cancel_and_purge_exports(self, export_ids: List[str], timeout_sec: float = 2.0) -> None:
        """Abort running exports for a deleted project and wait briefly for file handles to close."""
        targets = [eid for eid in export_ids if eid]
        if not targets:
            return
        with self._lock:
            for eid in targets:
                ev = self._cancel_events.get(eid)
                if ev is None:
                    ev = threading.Event()
                    self._cancel_events[eid] = ev
                ev.set()

        import time as _t
        deadline = _t.time() + max(0.0, timeout_sec)
        while _t.time() < deadline:
            with self._lock:
                still_running = any(eid in self._running for eid in targets)
            if not still_running:
                break
            _t.sleep(0.05)

        with self._lock:
            for eid in targets:
                if eid not in self._running:
                    self._cancel_events.pop(eid, None)

    def _emit(self, export_job_id: str, event_type: str) -> None:
        with session_scope() as db:
            ej = db.get(ExportJob, export_job_id)
            if not ej:
                return
            payload = {
                "export_job_id": ej.id,
                "project_id": ej.project_id,
                "state": ej.state,
                "progress_percent": ej.progress_percent,
                "status_message": ej.status_message,
                "error_message": ej.error_message,
                "output_file_size_bytes": ej.output_file_size_bytes,
            }
        job_event_bus.publish(export_job_id, event_type, payload)

    def _update(
        self,
        export_job_id: str,
        *,
        state: Optional[str] = None,
        progress: Optional[float] = None,
        message: Optional[str] = None,
        error: Optional[str] = None,
        size_bytes: Optional[int] = None,
        integrity: Optional[Dict[str, Any]] = None,
        finished: bool = False,
    ) -> None:
        with session_scope() as db:
            ej = db.get(ExportJob, export_job_id)
            if not ej:
                return
            if (ej.state == "CANCELLED" or self._get_cancel_event(export_job_id).is_set()) and state != "CANCELLED":
                return
            if state is not None:
                ej.state = state
            if progress is not None:
                ej.progress_percent = round(min(100.0, max(0.0, progress)), 1)
            if message is not None:
                ej.status_message = message
            if error is not None:
                ej.error_message = redact_secrets(error)
            if size_bytes is not None:
                ej.output_file_size_bytes = size_bytes
            if integrity is not None:
                ej.integrity_report_json = json.dumps(integrity, ensure_ascii=False)
            if finished:
                ej.finished_at = datetime.now(timezone.utc)
        self._emit(export_job_id, "export_progress")

    def _run_safe(self, export_job_id: str) -> None:
        try:
            self._run(export_job_id)
        except ExportCancelledError:
            self._update(
                export_job_id,
                state="CANCELLED",
                message="Đã hủy xuất video.",
                finished=True,
            )
        except Exception as exc:
            err = redact_secrets(str(exc))
            self._update(
                export_job_id,
                state="FAILED",
                message=f"Xuất video thất bại: {err[:180]}",
                error=err,
                finished=True,
            )
            with session_scope() as db:
                ej = db.get(ExportJob, export_job_id)
                if ej:
                    add_processing_log("EXPORTING", err, "ERROR", ej.project_id, ej.id)
        finally:
            with self._lock:
                self._running.discard(export_job_id)

    def _run(self, export_job_id: str) -> None:
        cancel_ev = self._get_cancel_event(export_job_id)
        with session_scope() as db:
            ej = db.get(ExportJob, export_job_id)
            if not ej:
                return
            project = db.get(Project, ej.project_id)
            media = db.scalar(select(MediaFile).where(MediaFile.project_id == ej.project_id))
            if not project or not media:
                raise RuntimeError("Không tìm thấy dự án hoặc video gốc.")
            segments = [
                s
                for s in db.scalars(
                    select(SubtitleSegment)
                    .where(SubtitleSegment.track_id == ej.track_id)
                    .order_by(SubtitleSegment.segment_index)
                ).all()
                if s.review_status != "skipped_credit" and not is_credit_or_metadata_line(s.original_text, s.translated_text)
            ]
            if not segments:
                raise RuntimeError("Track phụ đề trống, không thể xuất video.")

            options = json.loads(ej.options_json or "{}")
            source_video = Path(media.stored_path)
            out_path = Path(ej.output_path)
            total_dur = media.duration_seconds
            play_w = media.width or 1920
            play_h = media.height or 1080
            fmt = ej.format
            mode = ej.export_mode
            content_mode = ej.content_mode
            project_id = ej.project_id
            audio_mode = str(options.get("audio_mode") or "original")
            custom_audio_path: Optional[Path] = None
            if audio_mode != "original":
                dp = db.scalar(select(DubbingProject).where(DubbingProject.project_id == project_id))
                if not dp or not dp.mixed_audio_path or not Path(dp.mixed_audio_path).is_file():
                    raise RuntimeError("Không tìm thấy file bản trộn audio lồng tiếng của dự án.")
                custom_audio_path = Path(dp.mixed_audio_path)

        if out_path.resolve() == source_video.resolve():
            raise ValidationError("Không cho phép ghi đè file video gốc.")

        settings = get_settings()
        temp_sub: Optional[Path] = None
        temp_orig_sub: Optional[Path] = None

        self._update(
            export_job_id,
            state="EXPORTING",
            progress=3.0,
            message="Đang chuẩn bị dữ liệu phụ đề...",
        )

        try:
            bilingual_order = str(options.get("bilingual_order") or (options.get("ass_style") or {}).get("bilingual_order") or "translated_first")
            target_res = str(options.get("resolution") or "original")
            res_heights = {"2160p": 2160, "1440p": 1440, "1080p": 1080, "720p": 720, "480p": 480}
            if target_res in res_heights:
                ass_h = res_heights[target_res]
                ass_w = max(2, int(round((play_w * ass_h / max(1, play_h)) / 2)) * 2)
            else:
                ass_w, ass_h = play_w, play_h
            if mode == "burn_in":
                fallback_roi = extract_tight_ocr_roi_fallback(media)
                ass_text = format_ass(
                    segments,
                    content_mode=content_mode,
                    style_config=options.get("ass_style") or {},
                    play_res_x=ass_w,
                    play_res_y=ass_h,
                    bilingual_order=bilingual_order,
                    fallback_ocr_bbox=fallback_roi,
                )
                temp_sub = settings.temp_dir / f"export_{export_job_id}.ass"
                temp_sub.write_text(ass_text, encoding="utf-8")

                def _cb(pct: float) -> None:
                    self._update(
                        export_job_id,
                        state="EXPORTING",
                        progress=min(92.0, pct * 0.92),
                        message=f"Đang gắn cứng phụ đề vào {fmt.upper()} ({pct:.0f}%)...",
                    )

                burn_in_subtitles(
                    source_video,
                    temp_sub,
                    out_path,
                    resolution=str(options.get("resolution") or "original"),
                    crf=int(options.get("crf") or 20),
                    preset=str(options.get("preset") or "fast"),
                    total_duration=total_dur,
                    progress_cb=_cb,
                    cancel_event=cancel_ev,
                    container_format=fmt,
                    custom_audio_path=custom_audio_path,
                    audio_mode=audio_mode,
                )
            else:
                # Soft subtitle muxing: SRT for MP4/MOV (mov_text), VTT for WebM, ASS/SRT for MKV
                if fmt in {"mp4", "mov"}:
                    sub_text = format_srt(segments, content_mode=content_mode, bilingual_order=bilingual_order)
                    temp_sub = settings.temp_dir / f"export_{export_job_id}.srt"
                elif fmt == "webm":
                    sub_text = format_vtt(segments, content_mode=content_mode, bilingual_order=bilingual_order)
                    temp_sub = settings.temp_dir / f"export_{export_job_id}.vtt"
                else:
                    fallback_roi = extract_tight_ocr_roi_fallback(media)
                    sub_text = format_ass(
                        segments,
                        content_mode=content_mode,
                        style_config=options.get("ass_style") or {},
                        play_res_x=play_w,
                        play_res_y=play_h,
                        bilingual_order=bilingual_order,
                        fallback_ocr_bbox=fallback_roi,
                    )
                    temp_sub = settings.temp_dir / f"export_{export_job_id}.ass"
                temp_sub.write_text(sub_text, encoding="utf-8")

                track_title_map = {
                    "vietnamese": "Tiếng Việt (VietDub AI)",
                    "original": "Original Subtitles (VietDub AI)",
                    "bilingual": "Song ngữ Việt-Gốc (VietDub AI)",
                }
                track_title = track_title_map.get(content_mode, "Tiếng Việt (VietDub AI)")

                def _cb_soft(pct: float) -> None:
                    self._update(
                        export_job_id,
                        state="EXPORTING",
                        progress=min(92.0, pct * 0.92),
                        message=f"Đang đóng gói phụ đề rời {fmt.upper()} ({pct:.0f}%)...",
                    )

                with session_scope() as db:
                    proj_obj = db.get(Project, project_id)
                    src_lang_iso3 = to_iso639_2_lang(proj_obj.source_language if proj_obj else None)

                secondary_sub_cfg: Optional[Dict[str, Any]] = None
                has_orig_to_preserve = (
                    content_mode == "vietnamese"
                    and fmt in {"mp4", "mkv", "mov"}
                    and any(
                        (s.original_text or "").strip()
                        and (s.original_text or "").strip() != (s.translated_text or "").strip()
                        for s in segments
                    )
                )
                if has_orig_to_preserve:
                    if fmt in {"mp4", "mov"}:
                        orig_sub_text = format_srt(segments, content_mode="original", bilingual_order=bilingual_order)
                        temp_orig_sub = settings.temp_dir / f"export_{export_job_id}_orig.srt"
                    else:
                        orig_sub_text = format_ass(
                            segments,
                            content_mode="original",
                            style_config=options.get("ass_style") or {},
                            play_res_x=play_w,
                            play_res_y=play_h,
                            bilingual_order=bilingual_order,
                            fallback_ocr_bbox=extract_tight_ocr_roi_fallback(media),
                        )
                        temp_orig_sub = settings.temp_dir / f"export_{export_job_id}_orig.ass"
                    temp_orig_sub.write_text(orig_sub_text, encoding="utf-8")
                    secondary_sub_cfg = {
                        "path": temp_orig_sub,
                        "language": src_lang_iso3,
                        "title": "Original Subtitles (Hidden — VietDub AI)",
                    }

                mux_soft_subtitles(
                    source_video,
                    temp_sub,
                    out_path,
                    container_format=fmt,
                    language="vie",
                    track_title=track_title,
                    total_duration=total_dur,
                    progress_cb=_cb_soft,
                    cancel_event=cancel_ev,
                    secondary_subtitle=secondary_sub_cfg,
                    custom_audio_path=custom_audio_path,
                    audio_mode=audio_mode,
                )

            self._update(
                export_job_id,
                state="VERIFYING",
                progress=95.0,
                message="Đang kiểm tra toàn vẹn video đầu ra bằng FFprobe...",
            )
            integrity = verify_exported_video(source_video, out_path, export_mode=mode)

            self._update(
                export_job_id,
                state="COMPLETED",
                progress=100.0,
                message="Xuất video và kiểm tra toàn vẹn hoàn tất!",
                size_bytes=int(integrity["file_size_bytes"]),
                integrity=integrity,
                finished=True,
            )
            add_processing_log(
                "EXPORTING",
                f"Đã xuất video ({mode}/{fmt}): {out_path.name} ({integrity['file_size_bytes']} bytes).",
                "INFO",
                project_id,
                export_job_id,
            )
        finally:
            if temp_sub and temp_sub.exists():
                temp_sub.unlink(missing_ok=True)
            if temp_orig_sub and temp_orig_sub.exists():
                temp_orig_sub.unlink(missing_ok=True)


export_job_manager = ExportJobManager()
