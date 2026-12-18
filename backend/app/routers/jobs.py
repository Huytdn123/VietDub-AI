from __future__ import annotations

import asyncio
import json
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import delete, select
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.database import get_db
from app.models import (
    Job,
    JobChunk,
    MediaFile,
    Project,
    SubtitleChangeHistory,
    SubtitleSegment,
    SubtitleSuggestion,
    SubtitleTrack,
)
from app.pipeline.events import format_sse_data, job_event_bus
from app.pipeline.worker import ACTIVE_JOB_STATES, job_manager, ocr_preview_manager
from app.routers.serializers import serialize_job
from app.schemas import JobOut, RetranslateRequest, StartJobRequest
from app.services.settings_service import get_app_config, get_provider_config, update_provider_config

router = APIRouter(prefix="/api", tags=["jobs"])


@router.post("/projects/{project_id}/start", response_model=JobOut, status_code=status.HTTP_201_CREATED)
def start_project_job(
    project_id: str,
    payload: StartJobRequest = StartJobRequest(),
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    if not media:
        raise HTTPException(status_code=400, detail="Vui lòng nhập video trước khi bắt đầu xử lý.")

    active = db.scalar(
        select(Job).where(Job.project_id == project_id, Job.state.in_(ACTIVE_JOB_STATES))
    )
    if active:
        raise HTTPException(status_code=409, detail="Dự án đang có một tác vụ xử lý hoạt động.")

    app_cfg = get_app_config(db)
    chunk_dur = (
        payload.chunk_duration_seconds
        if ("chunk_duration_seconds" in payload.model_fields_set and payload.chunk_duration_seconds is not None)
        else int(app_cfg.get("chunk_duration_seconds") or 600)
    )
    overlap_sec = (
        payload.overlap_seconds
        if ("overlap_seconds" in payload.model_fields_set and payload.overlap_seconds is not None)
        else int(app_cfg.get("overlap_seconds") if app_cfg.get("overlap_seconds") is not None else 10)
    )
    translation_style = (
        payload.translation_style
        if ("translation_style" in payload.model_fields_set and payload.translation_style)
        else (project.translation_style or str(app_cfg.get("default_translation_style") or "natural"))
    )

    job = Job(
        project_id=project_id,
        state="PENDING",
        subtitle_mode=payload.subtitle_mode or project.subtitle_mode,
        provider_mode=payload.provider_mode or project.provider_mode,
        agy_enabled=False,
        translation_style=translation_style,
        source_language=payload.source_language or project.source_language,
        target_language=payload.target_language or project.target_language,
        selected_audio_stream=payload.selected_audio_stream,
        selected_subtitle_stream=payload.selected_subtitle_stream,
        chunk_duration_seconds=chunk_dur,
        overlap_seconds=overlap_sec,
        progress_percent=0.0,
        current_step_message="Đã đưa vào hàng đợi xử lý...",
    )
    db.add(job)
    db.flush()

    extra_options = {
        "enable_ocr_fallback": payload.enable_ocr_fallback,
        "ocr_engine": payload.ocr_engine,
        "confirm_full_asr_fallback": payload.confirm_full_asr_fallback,
        "custom_vocabulary": payload.custom_vocabulary,
        "translate_enabled": payload.translate_enabled,
    }
    job_id = job.id
    out = serialize_job(db, job)
    db.commit()

    job_manager.start_or_resume_job(job_id, extra_options=extra_options)
    return out


@router.post("/projects/{project_id}/retranslate", response_model=JobOut, status_code=status.HTTP_201_CREATED)
def retranslate_project_subtitles(
    project_id: str,
    payload: RetranslateRequest = RetranslateRequest(),
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    active = db.scalar(
        select(Job).where(Job.project_id == project_id, Job.state.in_(ACTIVE_JOB_STATES))
    )
    if active:
        raise HTTPException(status_code=409, detail="Dự án đang có một tác vụ xử lý hoạt động.")

    track = (
        db.get(SubtitleTrack, payload.track_id)
        if payload.track_id
        else db.scalar(
            select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
        )
    )
    if not track:
        track = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id))
    if not track or track.project_id != project_id:
        raise HTTPException(status_code=400, detail="Dự án chưa có track phụ đề để dịch lại.")

    segs = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == track.id).order_by(SubtitleSegment.segment_index)
    ).all()
    if not any((s.original_text or "").strip() for s in segs):
        raise HTTPException(status_code=400, detail="Chưa có lời thoại gốc để dịch lại.")

    if payload.scope == "selected" and not payload.selected_segment_ids:
        raise HTTPException(status_code=400, detail="Vui lòng chọn ít nhất một câu phụ đề để dịch lại.")

    prov_cfg = get_provider_config(db)
    chosen_model = (payload.model or "").strip() or str(prov_cfg.get("gemini_translation_model") or "gemini-4-hydrogen")
    if payload.save_model_as_default and payload.model and payload.model.strip():
        update_provider_config(db, {"gemini_translation_model": chosen_model})

    app_cfg = get_app_config(db)
    chosen_style = (
        payload.translation_style
        if payload.translation_style
        else (project.translation_style or str(app_cfg.get("default_translation_style") or "natural"))
    )
    if payload.translation_style:
        project.translation_style = chosen_style

    retranslate_options = {
        "retranslate": True,
        "translation_model": chosen_model,
        "retranslate_scope": payload.scope,
        "selected_segment_ids": list(payload.selected_segment_ids),
        "preserve_manual_edits": bool(payload.preserve_manual_edits),
        "target_track_id": track.id,
        "translate_enabled": True,
    }
    initial_checkpoint = {
        "probed": True,
        "source_ready": True,
        "translation_done": False,
        "retranslated_segment_ids": [],
        "options": retranslate_options,
    }

    job = Job(
        project_id=project_id,
        state="PENDING",
        subtitle_mode=project.subtitle_mode or "auto",
        provider_mode=project.provider_mode or "gemini_only",
        agy_enabled=False,
        translation_style=chosen_style,
        source_language=project.source_language or "auto",
        target_language=project.target_language or "vi",
        chunk_duration_seconds=int(app_cfg.get("chunk_duration_seconds") or 600),
        overlap_seconds=int(app_cfg.get("overlap_seconds") if app_cfg.get("overlap_seconds") is not None else 10),
        progress_percent=5.0,
        current_step_message=f"Đang chuẩn bị dịch lại bằng model {chosen_model}...",
        checkpoint_data_json=json.dumps(initial_checkpoint, ensure_ascii=False),
    )
    db.add(job)
    db.flush()

    job_id = job.id
    out = serialize_job(db, job)
    db.commit()

    job_manager.start_or_resume_job(job_id, extra_options=retranslate_options)
    return out


@router.get("/jobs", response_model=List[JobOut])
def list_jobs(db: Session = Depends(get_db)):
    jobs = db.scalars(select(Job).order_by(Job.created_at.desc()).limit(50)).all()
    return [serialize_job(db, j) for j in jobs]


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    return serialize_job(db, job)


@router.post("/jobs/{job_id}/resume", response_model=JobOut)
def resume_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    if job.state == "COMPLETED":
        return serialize_job(db, job)
    if job.state in ACTIVE_JOB_STATES and job.state != "PENDING":
        raise HTTPException(status_code=409, detail="Tác vụ đang chạy.")
    if job_manager.is_running(job_id):
        raise HTTPException(
            status_code=409,
            detail="Tác vụ đang hoàn tất lưu checkpoint tạm dừng, vui lòng chờ vài giây rồi thử lại.",
        )

    job.state = "PENDING"
    job.error_message = None
    job.current_step_message = "Đang khôi phục từ checkpoint..."
    job.finished_at = None
    out = serialize_job(db, job)
    db.commit()

    job_manager.start_or_resume_job(job_id, retry_failed_only=False)
    return out


@router.post("/jobs/{job_id}/pause", response_model=JobOut)
def pause_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    job_manager.pause_job(job_id)
    db.refresh(job)
    return serialize_job(db, job)


@router.post("/jobs/{job_id}/cancel", response_model=JobOut)
def cancel_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    job_manager.cancel_job(job_id)
    db.refresh(job)
    return serialize_job(db, job)


@router.post("/jobs/{job_id}/retry", response_model=JobOut)
def retry_failed_chunks(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    chunks = db.scalars(select(JobChunk).where(JobChunk.job_id == job_id, JobChunk.status == "FAILED")).all()
    for ch in chunks:
        ch.status = "PENDING"
        ch.error_message = None

    # Also clear source_ready only if chunks were incomplete
    try:
        cp = json.loads(job.checkpoint_data_json or "{}")
    except Exception:
        cp = {}
    if chunks:
        cp["source_ready"] = False
        job.checkpoint_data_json = json.dumps(cp, ensure_ascii=False)

    job.state = "PENDING"
    job.error_message = None
    job.failed_chunks = 0
    job.current_step_message = f"Đang thử lại {len(chunks)} chunk lỗi..." if chunks else "Đang thử lại từ checkpoint..."
    job.finished_at = None
    out = serialize_job(db, job)
    db.commit()

    job_manager.start_or_resume_job(job_id, retry_failed_only=True)
    return out


@router.post("/jobs/{job_id}/restart", response_model=JobOut)
def restart_job_from_scratch(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")
    if job.state in ACTIVE_JOB_STATES:
        raise HTTPException(
            status_code=409,
            detail="Tác vụ đang chạy. Vui lòng Tạm dừng hoặc Hủy trước khi làm lại từ đầu.",
        )

    project = db.get(Project, job.project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    ocr_preview_manager.cancel_extraction(job.project_id, reason="cancelled")
    job_manager.cancel_and_purge_jobs([job_id], timeout_sec=2.0)

    try:
        prev_cp = json.loads(job.checkpoint_data_json or "{}")
    except Exception:
        prev_cp = {}
    preserved_options = prev_cp.get("options") if isinstance(prev_cp, dict) and isinstance(prev_cp.get("options"), dict) else {}

    # Delete previous chunk checkpoints and auto-generated tracks/segments/suggestions for clean rerun
    db.execute(delete(JobChunk).where(JobChunk.job_id == job_id))

    generated_track_ids = db.scalars(
        select(SubtitleTrack.id).where(
            SubtitleTrack.project_id == job.project_id,
            SubtitleTrack.source_kind.in_(("ocr", "extracted", "ocr_plus_asr", "transcribed")),
        )
    ).all()
    if generated_track_ids:
        db.execute(delete(SubtitleSuggestion).where(SubtitleSuggestion.track_id.in_(generated_track_ids)))
        db.execute(delete(SubtitleChangeHistory).where(SubtitleChangeHistory.track_id.in_(generated_track_ids)))
        db.execute(delete(SubtitleSegment).where(SubtitleSegment.track_id.in_(generated_track_ids)))
        db.execute(delete(SubtitleTrack).where(SubtitleTrack.id.in_(generated_track_ids)))

    media = db.scalar(select(MediaFile).where(MediaFile.project_id == job.project_id))
    if media:
        try:
            ocr_probe = json.loads(media.ocr_probe_json or "{}")
            if not isinstance(ocr_probe, dict):
                ocr_probe = {}
        except Exception:
            ocr_probe = {}
        ocr_probe.pop("resume_checkpoint", None)
        ocr_probe["ocr_status"] = "idle"
        ocr_probe["progress_percent"] = 0.0
        ocr_probe["status_message"] = "Sẵn sàng quét lại từ đầu..."
        ocr_probe["segment_count"] = 0
        ocr_probe["frames_checked"] = 0
        ocr_probe["frames_with_text"] = 0
        ocr_probe["frames_empty"] = 0
        media.ocr_probe_json = json.dumps(ocr_probe, ensure_ascii=False)

    job.checkpoint_data_json = json.dumps({"options": preserved_options}, ensure_ascii=False)
    job.subtitle_mode = project.subtitle_mode or job.subtitle_mode
    job.state = "PENDING"
    job.progress_percent = 0.0
    job.total_chunks = 0
    job.completed_chunks = 0
    job.failed_chunks = 0
    job.detected_language = None
    job.error_message = None
    job.started_at = None
    job.finished_at = None
    job.current_step_message = "Đang khởi động lại từ đầu (0%)..."
    project.status = "processing"

    out = serialize_job(db, job)
    db.commit()

    job_manager.start_or_resume_job(job_id, retry_failed_only=False)
    return out


@router.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str, request: Request, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ.")

    try:
        initial_cp = json.loads(job.checkpoint_data_json or "{}")
        if not isinstance(initial_cp, dict):
            initial_cp = {}
    except Exception:
        initial_cp = {}

    initial_snapshot = {
        "event": "job_snapshot",
        "job_id": job.id,
        "project_id": job.project_id,
        "state": job.state,
        "progress_percent": job.progress_percent,
        "current_step_message": job.current_step_message,
        "total_chunks": job.total_chunks,
        "completed_chunks": job.completed_chunks,
        "failed_chunks": job.failed_chunks,
        "error_message": job.error_message,
        "checkpoint_data": initial_cp,
    }
    loop = asyncio.get_running_loop()
    queue = job_event_bus.subscribe(job_id, loop)

    async def _event_generator():
        try:
            yield {"event": "job_snapshot", "data": format_sse_data(initial_snapshot)}
            if job.state in {"COMPLETED", "FAILED", "CANCELLED"}:
                return
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield {"event": msg.get("event", "job_progress"), "data": format_sse_data(msg)}
                    if msg.get("state") in {"COMPLETED", "FAILED", "CANCELLED"}:
                        break
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "{}"}
        finally:
            job_event_bus.unsubscribe(job_id, queue)

    return EventSourceResponse(_event_generator())
