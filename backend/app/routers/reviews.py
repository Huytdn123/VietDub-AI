from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, load_only
from sse_starlette.sse import EventSourceResponse

from app.database import get_db
from app.models import (
    ExportJob,
    MediaFile,
    Project,
    SubtitleChangeHistory,
    SubtitleSegment,
    SubtitleSuggestion,
    SubtitleTrack,
)
from app.pipeline.events import format_sse_data, job_event_bus
from app.pipeline.export_worker import (
    build_export_qa_report,
    export_job_manager,
    resolve_safe_export_target,
)
from app.providers.gemini_provider import gemini_shorten_subtitle
from app.routers.serializers import serialize_segment
from app.schemas import (
    ExportJobOut,
    ExportQaReportOut,
    ExportVideoRequest,
    SmartLengthScanRequest,
    SubtitleChangeHistoryOut,
    SubtitleSuggestionOut,
    SuggestionBatchRequest,
    SuggestionManualEditRequest,
)
from app.security.secrets import get_gemini_api_key
from app.security.validators import ValidationError, sanitize_filename
from app.services.review_service import (
    accept_suggestion,
    batch_process_suggestions,
    manual_edit_suggestion,
    redo_track_change,
    reject_suggestion,
    scan_track_for_smart_length_suggestions,
    undo_track_change,
)
from app.services.settings_service import get_app_config, get_provider_config

router = APIRouter(prefix="/api", tags=["review-and-export"])


def _get_active_track(db: Session, project_id: str, track_id: Optional[str] = None) -> SubtitleTrack:
    if track_id:
        track = db.get(SubtitleTrack, track_id)
        if not track or track.project_id != project_id:
            raise HTTPException(status_code=404, detail="Không tìm thấy subtitle track.")
        return track
    track = db.scalar(
        select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
    )
    if not track:
        track = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id))
    if not track:
        raise HTTPException(status_code=404, detail="Dự án chưa có track phụ đề.")
    return track


def _serialize_suggestion(db: Session, sg: SubtitleSuggestion) -> SubtitleSuggestionOut:
    seg = db.get(SubtitleSegment, sg.segment_id)
    try:
        splits = json.loads(sg.proposed_splits_json) if sg.proposed_splits_json else []
    except Exception:
        splits = []
    return SubtitleSuggestionOut(
        id=sg.id,
        project_id=sg.project_id,
        track_id=sg.track_id,
        segment_id=sg.segment_id,
        segment_index=seg.segment_index if seg else None,
        start_seconds=seg.start_seconds if seg else None,
        end_seconds=seg.end_seconds if seg else None,
        source_provider=sg.source_provider,
        issue_type=sg.issue_type,
        severity=sg.severity,
        reason=sg.reason,
        original_text_snapshot=sg.original_text_snapshot,
        current_translation_snapshot=seg.translated_text if seg else sg.current_translation_snapshot,
        suggested_translation=sg.suggested_translation,
        action_kind=sg.action_kind,
        proposed_splits=splits,
        proposed_start_seconds=sg.proposed_start_seconds,
        proposed_end_seconds=sg.proposed_end_seconds,
        status=sg.status,
        resolved_text=sg.resolved_text,
        created_at=sg.created_at,
        updated_at=sg.updated_at,
    )


def _serialize_export_job(ej: ExportJob) -> ExportJobOut:
    try:
        integrity = json.loads(ej.integrity_report_json) if ej.integrity_report_json else {}
    except Exception:
        integrity = {}
    return ExportJobOut(
        id=ej.id,
        project_id=ej.project_id,
        track_id=ej.track_id,
        format=ej.format,
        export_mode=ej.export_mode,
        content_mode=ej.content_mode,
        output_filename=ej.output_filename,
        output_dir=ej.output_dir,
        output_path=ej.output_path,
        state=ej.state,
        progress_percent=ej.progress_percent,
        status_message=ej.status_message,
        error_message=ej.error_message,
        output_file_size_bytes=ej.output_file_size_bytes,
        integrity_report=integrity,
        download_url=f"/api/exports/jobs/{ej.id}/download" if ej.state == "COMPLETED" else None,
        created_at=ej.created_at,
        finished_at=ej.finished_at,
        updated_at=ej.updated_at,
    )


@router.get("/projects/{project_id}/suggestions", response_model=List[SubtitleSuggestionOut])
def list_suggestions(
    project_id: str,
    status_filter: Optional[str] = None,
    track_id: Optional[str] = None,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    track = db.scalar(
        select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
    )
    target_track_id = track_id or (track.id if track else None)
    if not target_track_id:
        return []

    stmt = select(SubtitleSuggestion).where(SubtitleSuggestion.track_id == target_track_id)
    if status_filter and status_filter != "all":
        stmt = stmt.where(SubtitleSuggestion.status == status_filter)
    rows = db.scalars(stmt.order_by(SubtitleSuggestion.created_at)).all()
    items = [_serialize_suggestion(db, r) for r in rows]
    items.sort(key=lambda x: (x.segment_index if x.segment_index is not None else 999999, x.created_at))
    return items


@router.post("/projects/{project_id}/suggestions/scan-length")
def scan_smart_length(
    project_id: str,
    payload: SmartLengthScanRequest = SmartLengthScanRequest(),
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    track = _get_active_track(db, project_id, payload.track_id)

    ai_fn = None
    if payload.use_ai_shorten and get_gemini_api_key():
        prov_cfg = get_provider_config(db)
        model_id = str(prov_cfg.get("gemini_translation_model") or "gemini-4-hydrogen")
        ai_fn = lambda orig, trans, max_tot, max_line_c, max_ln: gemini_shorten_subtitle(
            orig,
            trans,
            max_chars_total=max_tot,
            max_chars_per_line=max_line_c,
            max_lines=max_ln,
            model=model_id,
        )

    created = scan_track_for_smart_length_suggestions(db, project_id, track.id, ai_shorten_fn=ai_fn)
    return {
        "created_count": len(created),
        "suggestions": [_serialize_suggestion(db, s) for s in created],
    }


@router.post("/suggestions/{suggestion_id}/accept")
def accept_one_suggestion(suggestion_id: str, db: Session = Depends(get_db)):
    try:
        sg = accept_suggestion(db, suggestion_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    segs = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == sg.track_id).order_by(SubtitleSegment.segment_index)
    ).all()
    return {
        "suggestion": _serialize_suggestion(db, sg),
        "segments": [serialize_segment(s) for s in segs],
    }


@router.post("/suggestions/{suggestion_id}/reject")
def reject_one_suggestion(suggestion_id: str, db: Session = Depends(get_db)):
    try:
        sg = reject_suggestion(db, suggestion_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    segs = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == sg.track_id).order_by(SubtitleSegment.segment_index)
    ).all()
    return {
        "suggestion": _serialize_suggestion(db, sg),
        "segments": [serialize_segment(s) for s in segs],
    }


@router.post("/suggestions/{suggestion_id}/manual-edit")
def manual_edit_one_suggestion(
    suggestion_id: str,
    payload: SuggestionManualEditRequest,
    db: Session = Depends(get_db),
):
    try:
        sg = manual_edit_suggestion(db, suggestion_id, payload.translated_text, payload.original_text)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    segs = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == sg.track_id).order_by(SubtitleSegment.segment_index)
    ).all()
    return {
        "suggestion": _serialize_suggestion(db, sg),
        "segments": [serialize_segment(s) for s in segs],
    }


@router.post("/projects/{project_id}/suggestions/batch")
def batch_suggestions(project_id: str, payload: SuggestionBatchRequest, db: Session = Depends(get_db)):
    track = _get_active_track(db, project_id)
    affected = batch_process_suggestions(
        db,
        project_id=project_id,
        track_id=track.id,
        action=payload.action,
        suggestion_ids=payload.suggestion_ids,
    )
    segs = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == track.id).order_by(SubtitleSegment.segment_index)
    ).all()
    sugs = db.scalars(
        select(SubtitleSuggestion).where(SubtitleSuggestion.track_id == track.id).order_by(SubtitleSuggestion.created_at)
    ).all()
    sug_outs = [_serialize_suggestion(db, x) for x in sugs]
    sug_outs.sort(key=lambda x: (x.segment_index if x.segment_index is not None else 999999, x.created_at))
    return {
        "affected_count": affected,
        "segments": [serialize_segment(s) for s in segs],
        "suggestions": sug_outs,
    }


@router.get("/projects/{project_id}/history", response_model=List[SubtitleChangeHistoryOut])
def list_change_history(project_id: str, db: Session = Depends(get_db)):
    rows = db.scalars(
        select(SubtitleChangeHistory)
        .options(
            load_only(
                SubtitleChangeHistory.id,
                SubtitleChangeHistory.project_id,
                SubtitleChangeHistory.track_id,
                SubtitleChangeHistory.segment_id,
                SubtitleChangeHistory.suggestion_id,
                SubtitleChangeHistory.action,
                SubtitleChangeHistory.summary,
                SubtitleChangeHistory.is_undone,
                SubtitleChangeHistory.created_at,
            )
        )
        .where(SubtitleChangeHistory.project_id == project_id)
        .order_by(SubtitleChangeHistory.created_at.desc())
        .limit(20)
    ).all()
    return [SubtitleChangeHistoryOut.model_validate(r) for r in rows]


@router.post("/projects/{project_id}/history/undo")
def undo_change(project_id: str, db: Session = Depends(get_db)):
    track = _get_active_track(db, project_id)
    entry = undo_track_change(db, project_id, track.id)
    if not entry:
        raise HTTPException(status_code=400, detail="Không có thay đổi nào để hoàn tác (Undo).")
    segs = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == track.id).order_by(SubtitleSegment.segment_index)
    ).all()
    sugs = db.scalars(select(SubtitleSuggestion).where(SubtitleSuggestion.track_id == track.id)).all()
    return {
        "undone_action": entry.summary,
        "segments": [serialize_segment(s) for s in segs],
        "suggestions": [_serialize_suggestion(db, x) for x in sugs],
    }


@router.post("/projects/{project_id}/history/redo")
def redo_change(project_id: str, db: Session = Depends(get_db)):
    track = _get_active_track(db, project_id)
    entry = redo_track_change(db, project_id, track.id)
    if not entry:
        raise HTTPException(status_code=400, detail="Không có thay đổi nào để làm lại (Redo).")
    segs = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == track.id).order_by(SubtitleSegment.segment_index)
    ).all()
    sugs = db.scalars(select(SubtitleSuggestion).where(SubtitleSuggestion.track_id == track.id)).all()
    return {
        "redone_action": entry.summary,
        "segments": [serialize_segment(s) for s in segs],
        "suggestions": [_serialize_suggestion(db, x) for x in sugs],
    }


@router.get("/projects/{project_id}/export/qa", response_model=ExportQaReportOut)
def get_export_qa(
    project_id: str,
    track_id: Optional[str] = None,
    content_mode: str = "vietnamese",
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    return build_export_qa_report(db, project_id, track_id=track_id, content_mode=content_mode)


@router.post("/projects/{project_id}/export/video", response_model=ExportJobOut, status_code=status.HTTP_201_CREATED)
def start_video_export_job(project_id: str, payload: ExportVideoRequest, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    if not media or not Path(media.stored_path).is_file():
        raise HTTPException(status_code=400, detail="Dự án chưa có video gốc để xuất.")

    track = _get_active_track(db, project_id, payload.track_id)
    qa = build_export_qa_report(db, project_id, track_id=track.id, content_mode=payload.content_mode)
    if not qa.can_export_cleanly and not payload.acknowledge_warnings:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Có {qa.pending_suggestions_count} đề xuất chờ duyệt, {qa.critical_errors_count} lỗi nghiêm trọng "
                f"và {qa.warnings_count} cảnh báo. Hãy kiểm tra lại hoặc xác nhận Export Anyway."
            ),
        )

    if payload.export_mode == "soft" and payload.format == "avi":
        raise HTTPException(status_code=400, detail="Định dạng AVI không hỗ trợ phụ đề rời (soft subtitle); hãy chọn Burn-in hoặc MKV/MP4.")

    from app.media.ffmpeg import detect_container_format
    target_format = detect_container_format(Path(media.stored_path)) if payload.format == "auto" else payload.format
    if payload.export_mode == "soft" and target_format == "avi":
        raise HTTPException(status_code=400, detail="Định dạng AVI không hỗ trợ phụ đề rời (soft subtitle); hãy chọn Burn-in hoặc MKV/MP4.")

    default_stem = f"{Path(sanitize_filename(project.name, fallback='vietdub')).stem}_{payload.content_mode}_{payload.export_mode}"
    try:
        out_dir, out_path, out_name = resolve_safe_export_target(
            requested_dir=payload.output_dir,
            requested_filename=payload.output_filename,
            default_stem=default_stem,
            extension=target_format,
            source_video_path=Path(media.stored_path),
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    app_cfg = get_app_config(db)
    base_ass_style = dict(app_cfg.get("ass_style") or {})
    if "ass_style" in payload.model_fields_set and payload.ass_style is not None:
        merged_ass_style = {
            **payload.ass_style.model_dump(),
            **base_ass_style,
            **payload.ass_style.model_dump(exclude_unset=True),
        }
    else:
        merged_ass_style = {**payload.ass_style.model_dump(), **base_ass_style}

    quality_crf_map = {
        "original": 16,
        "high": 14,
        "balanced": 20,
        "compact": 26,
    }
    resolved_crf = (
        payload.crf
        if "crf" in payload.model_fields_set
        else quality_crf_map.get(payload.quality, 16)
    )
    resolved_preset = payload.preset
    if "preset" not in payload.model_fields_set and payload.quality == "original":
        resolved_preset = "fast"

    if payload.audio_mode != "original":
        from app.models import DubbingProject

        dp = db.scalar(select(DubbingProject).where(DubbingProject.project_id == project_id))
        if not dp or not dp.mixed_audio_path or not Path(dp.mixed_audio_path).is_file():
            raise HTTPException(
                status_code=400,
                detail="Dự án chưa có bản trộn audio lồng tiếng Local TTS. Hãy tạo giọng và trộn audio ở trang Lồng tiếng trước.",
            )

    options = {
        "ass_style": merged_ass_style,
        "bilingual_order": payload.bilingual_order,
        "resolution": payload.resolution,
        "quality": payload.quality,
        "crf": resolved_crf,
        "preset": resolved_preset,
        "audio_mode": payload.audio_mode,
    }
    ej = ExportJob(
        project_id=project_id,
        track_id=track.id,
        format=target_format,
        export_mode=payload.export_mode,
        content_mode=payload.content_mode,
        output_filename=out_name,
        output_dir=str(out_dir),
        output_path=str(out_path),
        options_json=json.dumps(options, ensure_ascii=False),
        state="PENDING",
        progress_percent=0.0,
        status_message="Đã xếp hàng chờ xuất video...",
    )
    db.add(ej)
    db.flush()
    out = _serialize_export_job(ej)
    ej_id = ej.id
    db.commit()

    export_job_manager.start_export(ej_id)
    return out


@router.get("/projects/{project_id}/export/jobs", response_model=List[ExportJobOut])
def list_project_export_jobs(project_id: str, db: Session = Depends(get_db)):
    rows = db.scalars(
        select(ExportJob).where(ExportJob.project_id == project_id).order_by(ExportJob.created_at.desc()).limit(20)
    ).all()
    return [_serialize_export_job(r) for r in rows]


@router.get("/exports/jobs/{export_job_id}", response_model=ExportJobOut)
def get_export_job(export_job_id: str, db: Session = Depends(get_db)):
    ej = db.get(ExportJob, export_job_id)
    if not ej:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ xuất video.")
    return _serialize_export_job(ej)


@router.post("/exports/jobs/{export_job_id}/cancel", response_model=ExportJobOut)
def cancel_export_job(export_job_id: str, db: Session = Depends(get_db)):
    ej = db.get(ExportJob, export_job_id)
    if not ej:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ xuất video.")
    export_job_manager.cancel_export(export_job_id)
    db.refresh(ej)
    return _serialize_export_job(ej)


@router.post("/exports/jobs/{export_job_id}/retry", response_model=ExportJobOut)
def retry_export_job(export_job_id: str, db: Session = Depends(get_db)):
    ej = db.get(ExportJob, export_job_id)
    if not ej:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ xuất video.")
    if ej.state in {"PENDING", "EXPORTING", "VERIFYING"}:
        raise HTTPException(status_code=409, detail="Tác vụ xuất đang chạy.")

    media = db.scalar(select(MediaFile).where(MediaFile.project_id == ej.project_id))
    if media:
        out_path = Path(ej.output_path)
        if out_path.exists():
            # Ensure clean unique path on retry without touching source
            _, new_path, new_name = resolve_safe_export_target(
                requested_dir=ej.output_dir,
                requested_filename=ej.output_filename,
                default_stem=Path(ej.output_filename).stem,
                extension=ej.format,
                source_video_path=Path(media.stored_path),
            )
            ej.output_path = str(new_path)
            ej.output_filename = new_name

    ej.state = "PENDING"
    ej.progress_percent = 0.0
    ej.error_message = None
    ej.status_message = "Đang thử lại xuất video..."
    ej.finished_at = None
    out = _serialize_export_job(ej)
    db.commit()

    export_job_manager.start_export(export_job_id)
    return out


@router.get("/exports/jobs/{export_job_id}/events")
async def stream_export_job_events(export_job_id: str, request: Request, db: Session = Depends(get_db)):
    ej = db.get(ExportJob, export_job_id)
    if not ej:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ xuất video.")

    initial = {
        "event": "export_snapshot",
        "export_job_id": ej.id,
        "project_id": ej.project_id,
        "state": ej.state,
        "progress_percent": ej.progress_percent,
        "status_message": ej.status_message,
        "error_message": ej.error_message,
        "output_file_size_bytes": ej.output_file_size_bytes,
    }
    loop = asyncio.get_running_loop()
    queue = job_event_bus.subscribe(export_job_id, loop)

    async def _gen():
        try:
            yield {"event": "export_snapshot", "data": format_sse_data(initial)}
            if ej.state in {"COMPLETED", "FAILED", "CANCELLED"}:
                return
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield {"event": msg.get("event", "export_progress"), "data": format_sse_data(msg)}
                    if msg.get("state") in {"COMPLETED", "FAILED", "CANCELLED"}:
                        break
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "{}"}
        finally:
            job_event_bus.unsubscribe(export_job_id, queue)

    return EventSourceResponse(_gen())


@router.get("/exports/jobs/{export_job_id}/download")
def download_export_job_file(export_job_id: str, db: Session = Depends(get_db)):
    ej = db.get(ExportJob, export_job_id)
    if not ej:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ xuất video.")
    file_path = Path(ej.output_path)
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="File video đã xuất không tồn tại trên ổ đĩa.")
    return FileResponse(path=str(file_path), filename=ej.output_filename)
