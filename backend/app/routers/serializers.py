from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from app.media.ffmpeg import detect_container_format

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Job, JobChunk, MediaFile, Project, SubtitleSegment, SubtitleSuggestion, SubtitleTrack
from app.schemas import (
    JobChunkOut,
    JobOut,
    MediaFileOut,
    MediaTrackAudio,
    MediaTrackSubtitle,
    ProjectSummaryOut,
    SubtitleSegmentOut,
    SubtitleTrackOut,
)


def _ensure_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """Attach UTC tzinfo to naive SQLite datetimes so JSON ISO strings include +00:00."""
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def serialize_track(track: SubtitleTrack) -> SubtitleTrackOut:
    try:
        style_cfg = json.loads(getattr(track, "style_config_json", "{}") or "{}")
        if not isinstance(style_cfg, dict):
            style_cfg = {}
    except Exception:
        style_cfg = {}
    return SubtitleTrackOut(
        id=track.id,
        project_id=track.project_id,
        name=track.name,
        source_kind=track.source_kind,
        language=track.language,
        stream_index=track.stream_index,
        is_active=track.is_active,
        style_config=style_cfg,
        created_at=track.created_at,
    )


def serialize_media(media: MediaFile, *, ocr_segment_count_override: Optional[int] = None) -> MediaFileOut:
    audio_raw = json.loads(media.audio_tracks_json or "[]")
    sub_raw = json.loads(media.subtitle_tracks_json or "[]")
    try:
        ocr_probe = json.loads(getattr(media, "ocr_probe_json", "{}") or "{}")
        if not isinstance(ocr_probe, dict):
            ocr_probe = {}
    except Exception:
        ocr_probe = {}
    sub_tracks = [MediaTrackSubtitle(**x) for x in sub_raw]
    has_valid_sub = any(t.is_text_based and t.has_content for t in sub_tracks)
    has_burned = bool(getattr(media, "has_burned_in_subtitles", False))
    samples = [str(s) for s in (ocr_probe.get("sample_texts") or []) if str(s).strip()]

    report = ocr_probe.get("report") if isinstance(ocr_probe.get("report"), dict) else None
    ocr_seg_count = (
        int(ocr_segment_count_override)
        if ocr_segment_count_override is not None
        else int(ocr_probe.get("segment_count") or (report.get("segments_after_grouping") if report else 0) or 0)
    )
    raw_ocr_status = str(ocr_probe.get("ocr_status") or "").strip()
    if raw_ocr_status not in {"not_run", "detected", "extracting", "paused", "cancelled", "extracted", "low_confidence", "failed"}:
        raw_ocr_status = "detected" if has_burned else "not_run"

    # Never mark OCR extraction succeeded if segment count is 0
    if raw_ocr_status == "extracted" and ocr_seg_count == 0:
        raw_ocr_status = "failed"
    if has_burned and raw_ocr_status == "not_run":
        raw_ocr_status = "detected"

    conf_level = str(ocr_probe.get("confidence_level") or ("medium" if has_burned else "none"))
    avg_conf = float(ocr_probe.get("avg_confidence") or (report.get("avg_confidence") if report else 0.0) or 0.0)
    ocr_progress = float(ocr_probe.get("progress_percent") or (100.0 if raw_ocr_status in {"extracted", "low_confidence"} else 0.0))
    ocr_msg = str(ocr_probe.get("status_message") or "")
    ocr_frames_checked = int(ocr_probe.get("frames_checked") or (report.get("frames_sampled") if report else 0) or 0)
    ocr_frames_with_text = int(ocr_probe.get("frames_with_text") or (report.get("frames_with_text") if report else 0) or 0)
    ocr_frames_empty = int(ocr_probe.get("frames_empty") or (report.get("frames_empty") if report else 0) or 0)
    ocr_elapsed = float(ocr_probe.get("elapsed_seconds") or (report.get("elapsed_seconds") if report else 0.0) or 0.0)
    ocr_processed = float(ocr_probe.get("processed_seconds") or (media.duration_seconds if raw_ocr_status == "extracted" else 0.0) or 0.0)
    ocr_speed = float(ocr_probe.get("speed_fps") or 0.0)
    ocr_eta = float(ocr_probe.get("eta_seconds") or 0.0)
    ocr_ram = float(ocr_probe.get("ram_mb") or (report.get("ram_mb") if report else 0.0) or 0.0)
    ocr_cpu = float(ocr_probe.get("cpu_percent") or (report.get("cpu_percent") if report else 0.0) or 0.0)
    ocr_mode = str(ocr_probe.get("ocr_mode") or (report.get("ocr_mode") if report else "balanced") or "balanced")
    custom_boxes = [x for x in (ocr_probe.get("custom_roi_boxes") or []) if isinstance(x, dict)]
    detected_boxes = [x for x in (ocr_probe.get("detected_roi_boxes") or []) if isinstance(x, dict)]
    ocr_roi_box = ocr_probe.get("custom_roi_box") or (report.get("roi_box_used") if report else (detected_boxes[0] if detected_boxes else None))
    ocr_roi_boxes = custom_boxes if "custom_roi_boxes" in ocr_probe else detected_boxes
    ocr_curr_interval = float(ocr_probe.get("current_interval_seconds") or (report.get("sample_interval_seconds") if report else 0.5) or 0.5)
    cov_ratio = float(ocr_probe.get("coverage_ratio") or (report.get("coverage_ratio") if report else 0.0) or 0.0)
    missing_ivs = list(ocr_probe.get("missing_intervals") or (report.get("missing_intervals") if report else []) or [])
    uncertain_gaps = bool(ocr_probe.get("uncertain_gaps") if "uncertain_gaps" in ocr_probe else (report.get("uncertain_gaps") if report else False))

    # Strict source priority: 1. Text track -> 2. OCR burned-in -> 3. ASR
    if has_valid_sub:
        recommended_mode = "extract_track"
    elif raw_ocr_status == "extracted" and media.has_audio and missing_ivs and not uncertain_gaps and cov_ratio < 0.85:
        recommended_mode = "ocr_plus_asr"
    elif has_burned or raw_ocr_status in {"detected", "extracting", "paused", "extracted"}:
        recommended_mode = "ocr_burned_in"
    elif media.has_audio:
        recommended_mode = "transcribe_audio"
    else:
        recommended_mode = "ocr_burned_in"

    if has_valid_sub:
        summary = f"Phụ đề có sẵn trong video ({sum(1 for t in sub_tracks if t.is_text_based and t.has_content)} track hợp lệ)."
    elif raw_ocr_status == "extracting":
        summary = ocr_msg or f"Đang trích xuất phụ đề OCR từ khung hình ({ocr_progress:.0f}%)..."
    elif raw_ocr_status == "paused":
        summary = ocr_msg or f"Đã tạm dừng trích xuất OCR ({ocr_frames_checked} frame đã kiểm tra, đã giải phóng tài nguyên)."
    elif raw_ocr_status == "cancelled":
        summary = ocr_msg or "Đã hủy trích xuất OCR và giải phóng tài nguyên."
    elif raw_ocr_status == "extracted":
        summary = f"OCR đã trích xuất thành công {ocr_seg_count} câu phụ đề (độ tin cậy {int(round(avg_conf * 100))}%, độ phủ {int(round(cov_ratio * 100))}%)."
    elif raw_ocr_status == "low_confidence":
        summary = f"OCR trích xuất được {ocr_seg_count} câu nhưng độ tin cậy/độ phủ thấp ({int(round(cov_ratio * 100))}%) — nên kiểm tra hoặc kết hợp ASR."
    elif raw_ocr_status == "failed":
        summary = (
            (report.get("failure_reason") if report else None)
            or "OCR đã phát hiện mẫu chữ nhưng chưa trích xuất được câu phụ đề nào — hãy kiểm tra OCR Debug Report hoặc điều chỉnh vùng quét."
        )
    elif raw_ocr_status == "detected" or has_burned:
        summary = "OCR đã phát hiện mẫu chữ ghép cứng trên khung hình — chưa trích xuất thành danh sách câu phụ đề."
    elif media.has_audio:
        summary = "Không tìm thấy phụ đề có sẵn hoặc chữ ghép cứng — cần nhận dạng giọng nói (ASR)."
    else:
        summary = "Video không có phụ đề và không có âm thanh — có thể bật OCR thủ công nếu có chữ."

    return MediaFileOut(
        id=media.id,
        project_id=media.project_id,
        original_filename=media.original_filename,
        mime_type=media.mime_type,
        file_size_bytes=media.file_size_bytes,
        duration_seconds=media.duration_seconds,
        width=media.width,
        height=media.height,
        fps=media.fps,
        video_codec=media.video_codec,
        source_format=detect_container_format(Path(media.stored_path)) if media.stored_path else "mp4",
        audio_tracks=[MediaTrackAudio(**x) for x in audio_raw],
        subtitle_tracks=sub_tracks,
        detected_case=media.detected_case,
        has_audio=media.has_audio,
        has_embedded_subtitles=media.has_embedded_subtitles,
        has_valid_subtitle_track=has_valid_sub,
        has_burned_in_subtitles=has_burned,
        burned_in_sample_texts=samples,
        subtitle_source_summary=summary,
        ocr_status=raw_ocr_status,
        ocr_confidence_level=conf_level,
        ocr_avg_confidence=round(avg_conf, 3),
        ocr_progress_percent=round(ocr_progress, 1),
        ocr_status_message=ocr_msg,
        ocr_segment_count=ocr_seg_count,
        ocr_mode=ocr_mode,
        ocr_roi_box=ocr_roi_box,
        ocr_roi_boxes=ocr_roi_boxes,
        ocr_frames_checked=ocr_frames_checked,
        ocr_frames_with_text=ocr_frames_with_text,
        ocr_frames_empty=ocr_frames_empty,
        ocr_elapsed_seconds=round(ocr_elapsed, 1),
        ocr_processed_seconds=round(ocr_processed, 1),
        ocr_speed_fps=round(ocr_speed, 2),
        ocr_eta_seconds=round(ocr_eta, 1),
        ocr_ram_mb=round(ocr_ram, 1),
        ocr_cpu_percent=round(ocr_cpu, 1),
        ocr_current_interval_seconds=round(ocr_curr_interval, 1),
        ocr_coverage_ratio=round(cov_ratio, 3),
        ocr_missing_intervals=missing_ivs,
        ocr_uncertain_gaps=uncertain_gaps,
        ocr_debug_report=report,
        recommended_subtitle_mode=recommended_mode,
        created_at=media.created_at,
    )


def serialize_job(db: Session, job: Job) -> JobOut:
    chunks = db.scalars(
        select(JobChunk).where(JobChunk.job_id == job.id).order_by(JobChunk.chunk_index)
    ).all()
    try:
        cp = json.loads(job.checkpoint_data_json or "{}")
    except Exception:
        cp = {}
    raw_mode = job.provider_mode or "gemini_only"
    norm_mode = "gemini_high_quality" if raw_mode in {"gemini_high_quality", "gemini_agy_high_quality"} else "gemini_only"
    return JobOut(
        id=job.id,
        project_id=job.project_id,
        state=job.state,
        subtitle_mode=job.subtitle_mode,
        provider_mode=norm_mode,
        translation_style=job.translation_style,
        source_language=job.source_language,
        target_language=job.target_language,
        detected_language=job.detected_language,
        selected_audio_stream=job.selected_audio_stream,
        selected_subtitle_stream=job.selected_subtitle_stream,
        chunk_duration_seconds=job.chunk_duration_seconds,
        overlap_seconds=job.overlap_seconds,
        progress_percent=job.progress_percent,
        current_step_message=job.current_step_message,
        total_chunks=job.total_chunks,
        completed_chunks=job.completed_chunks,
        failed_chunks=job.failed_chunks,
        error_message=job.error_message,
        checkpoint_data=cp,
        chunks=[JobChunkOut.model_validate(c) for c in chunks],
        started_at=_ensure_utc(job.started_at),
        finished_at=_ensure_utc(job.finished_at),
        created_at=_ensure_utc(job.created_at),
        updated_at=_ensure_utc(job.updated_at),
    )


def serialize_project_summary(db: Session, project: Project) -> ProjectSummaryOut:
    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project.id))
    latest_job = db.scalar(
        select(Job).where(Job.project_id == project.id).order_by(Job.created_at.desc())
    )
    active_track = db.scalar(
        select(SubtitleTrack).where(SubtitleTrack.project_id == project.id, SubtitleTrack.is_active.is_(True))
    )
    seg_count = 0
    if active_track:
        seg_count = int(
            db.scalar(
                select(func.count(SubtitleSegment.id)).where(SubtitleSegment.track_id == active_track.id)
            )
            or 0
        )
    pending_review_count = int(
        db.scalar(
            select(func.count(SubtitleSuggestion.id)).where(
                SubtitleSuggestion.project_id == project.id,
                SubtitleSuggestion.status == "pending",
            )
        )
        or 0
    )
    try:
        chars = json.loads(project.characters_json or "[]")
    except Exception:
        chars = []

    proj_style = {}
    try:
        proj_style = json.loads(getattr(project, "subtitle_style_json", "{}") or "{}")
        if not isinstance(proj_style, dict):
            proj_style = {}
    except Exception:
        proj_style = {}
    if active_track and getattr(active_track, "style_config_json", "{}"):
        try:
            track_style = json.loads(active_track.style_config_json or "{}")
            if isinstance(track_style, dict) and track_style:
                proj_style = {**proj_style, **track_style}
        except Exception:
            pass

    raw_pm = project.provider_mode or "gemini_only"
    norm_pm = "gemini_high_quality" if raw_pm in {"gemini_high_quality", "gemini_agy_high_quality"} else "gemini_only"
    return ProjectSummaryOut(
        id=project.id,
        name=project.name,
        description=project.description,
        source_type=project.source_type,
        source_url=project.source_url,
        source_language=project.source_language,
        target_language=project.target_language,
        provider_mode=norm_pm,
        translation_style=project.translation_style,
        subtitle_mode=project.subtitle_mode,
        status=project.status,
        context_summary=project.context_summary,
        characters=chars,
        subtitle_style=proj_style,
        created_at=_ensure_utc(project.created_at),
        updated_at=_ensure_utc(project.updated_at),
        media=serialize_media(media) if media else None,
        latest_job=serialize_job(db, latest_job) if latest_job else None,
        segment_count=seg_count,
        pending_review_count=pending_review_count,
    )


def serialize_segment(seg: SubtitleSegment) -> SubtitleSegmentOut:
    try:
        issues = json.loads(seg.validation_issues_json or "[]")
    except Exception:
        issues = []
    try:
        bbox = json.loads(getattr(seg, "bbox_json", None) or "null")
        if not isinstance(bbox, dict):
            bbox = None
    except Exception:
        bbox = None
    try:
        style_override = json.loads(getattr(seg, "style_override_json", None) or "null")
        if not isinstance(style_override, dict):
            style_override = None
    except Exception:
        style_override = None
    return SubtitleSegmentOut(
        id=seg.id,
        project_id=seg.project_id,
        track_id=seg.track_id,
        segment_index=seg.segment_index,
        start_seconds=seg.start_seconds,
        end_seconds=seg.end_seconds,
        original_text=seg.original_text,
        translated_text=seg.translated_text,
        speaker_id=seg.speaker_id,
        confidence=seg.confidence,
        review_status=seg.review_status,
        review_note=seg.review_note,
        validation_issues=issues,
        region_id=getattr(seg, "region_id", "default") or "default",
        bbox=bbox,
        style_override=style_override,
        updated_at=_ensure_utc(seg.updated_at),
    )
