"""REST + SSE router for Audio-only Speaker Diarization, UUID Correction Memory & Audio Sample Preview."""
from __future__ import annotations

import asyncio
import json
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.database import get_db
from app.models import DubbingJob, ExportJob, SpeakerJob
from app.pipeline.dubbing_worker import dubbing_job_manager
from app.pipeline.events import format_sse_data, job_event_bus
from app.pipeline.speaker_worker import _serialize_speaker_job, speaker_job_manager
from app.security.validators import ValidationError
from app.services.dubbing_service import ensure_dubbing_project
from app.services.speaker_engine import (
    DEFAULT_CLUSTER_THRESHOLD,
    check_speaker_models,
    download_speaker_models,
    stream_audio_sample_wav_bytes,
)
from app.services.speaker_service import (
    assign_segment_speaker,
    build_speaker_state_payload,
    confirm_speaker_voice,
    merge_speakers,
    rename_speaker,
    resolve_project_audio_source,
    set_segment_voice_override,
    set_speaker_voice,
    split_speaker,
    undo_last_correction,
)
from app.services.voice_recommender import recommend_voices_for_project

router = APIRouter(prefix="/api", tags=["speakers-audio-only"])


class AnalyzeSpeakersRequest(BaseModel):
    cluster_threshold: float = Field(default=DEFAULT_CLUSTER_THRESHOLD, ge=0.45, le=1.10)
    auto_assign_voices: bool = True
    audio_stream_index: Optional[int] = Field(default=None, ge=0, le=16)
    fresh_reset: bool = True


class RenameSpeakerRequest(BaseModel):
    display_name: str = Field(min_length=1, max_length=128)


class SpeakerVoiceRequest(BaseModel):
    voice_id: Optional[str] = Field(default=None, max_length=128)
    style: Optional[str] = Field(default=None, max_length=32)
    speech_rate: Optional[float] = Field(default=None, ge=0.75, le=1.5)
    volume: Optional[float] = Field(default=None, ge=0.0, le=2.0)


class MergeSpeakersRequest(BaseModel):
    source_speaker_uuid: str = Field(min_length=1)
    target_speaker_uuid: str = Field(min_length=1)


class SplitSpeakerRequest(BaseModel):
    source_speaker_uuid: str = Field(min_length=1)
    subtitle_segment_ids: List[str] = Field(min_length=1)
    new_display_name: Optional[str] = Field(default=None, max_length=128)
    new_voice_id: Optional[str] = Field(default=None, max_length=128)


class AssignSegmentSpeakerRequest(BaseModel):
    speaker_uuid: Optional[str] = None


class SegmentVoiceOverrideRequest(BaseModel):
    voice_id: Optional[str] = Field(default=None, max_length=128)


class RecommendVoicesRequest(BaseModel):
    apply_to_unlocked: bool = False


class ConfirmSpeakerVoiceRequest(BaseModel):
    voice_id: Optional[str] = Field(default=None, max_length=128)


@router.get("/speakers/models/status")
def get_speaker_models_status():
    return check_speaker_models()


class DownloadSpeakerModelsRequest(BaseModel):
    force: bool = False


@router.post("/speakers/models/download")
def download_speaker_models_endpoint(payload: DownloadSpeakerModelsRequest = DownloadSpeakerModelsRequest()):
    try:
        return download_speaker_models(force=payload.force)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không thể tải model âm thanh: {exc}") from exc


@router.get("/projects/{project_id}/speakers")
def get_project_speakers(project_id: str, db: Session = Depends(get_db)):
    try:
        dp = ensure_dubbing_project(db, project_id, skip_sync_if_unchanged=True)
        return build_speaker_state_payload(db, dp)
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/projects/{project_id}/speakers/analyze")
def analyze_project_speakers(
    project_id: str,
    payload: AnalyzeSpeakersRequest = AnalyzeSpeakersRequest(),
    db: Session = Depends(get_db),
):
    model_info = check_speaker_models()
    if not model_info["ready"]:
        raise HTTPException(
            status_code=400,
            detail=f"Model phân tách người nói chưa sẵn sàng ({', '.join(model_info['missing_models']) or model_info['dependency_error']}).",
        )
    if speaker_job_manager.has_active_jobs():
        raise HTTPException(status_code=409, detail="Đang có tác vụ phân tích người nói khác chạy nền.")
    if dubbing_job_manager.has_active_jobs() or db.scalar(
        select(DubbingJob).where(DubbingJob.state.in_(["PENDING", "RUNNING", "PROCESSING"]))
    ):
        raise HTTPException(status_code=409, detail="Đang chạy Local TTS/Lồng tiếng — vui lòng chờ xong để tránh quá tải RAM.")
    if db.scalar(select(ExportJob).where(ExportJob.state.in_(["PENDING", "RUNNING", "PROCESSING"]))):
        raise HTTPException(status_code=409, detail="Đang xuất video nặng — tạm hoãn phân tích người nói.")

    dp = ensure_dubbing_project(db, project_id)
    if not resolve_project_audio_source(db, project_id):
        raise HTTPException(status_code=400, detail="Dự án chưa có file âm thanh hoặc video gốc có tiếng.")

    job = SpeakerJob(
        dubbing_project_id=dp.id,
        project_id=project_id,
        state="PENDING",
        progress_percent=0.0,
        current_step_message="Đã đưa tác vụ phân tích người nói (chỉ âm thanh) vào hàng đợi...",
        options_json=json.dumps(payload.model_dump(), ensure_ascii=False),
    )
    db.add(job)
    db.flush()
    out = _serialize_speaker_job(job)
    db.commit()
    speaker_job_manager.start_job(job.id)
    return out


@router.post("/projects/{project_id}/speakers/merge")
def merge_project_speakers(project_id: str, payload: MergeSpeakersRequest, db: Session = Depends(get_db)):
    try:
        return merge_speakers(db, project_id, payload.source_speaker_uuid, payload.target_speaker_uuid)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/projects/{project_id}/speakers/split")
def split_project_speaker(project_id: str, payload: SplitSpeakerRequest, db: Session = Depends(get_db)):
    try:
        return split_speaker(
            db,
            project_id,
            payload.source_speaker_uuid,
            payload.subtitle_segment_ids,
            new_display_name=payload.new_display_name,
            new_voice_id=payload.new_voice_id,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/projects/{project_id}/speakers/undo")
def undo_speaker_correction(project_id: str, db: Session = Depends(get_db)):
    try:
        return undo_last_correction(db, project_id)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/projects/{project_id}/speakers/{speaker_uuid}/rename")
def rename_project_speaker(
    project_id: str,
    speaker_uuid: str,
    payload: RenameSpeakerRequest,
    db: Session = Depends(get_db),
):
    try:
        return rename_speaker(db, project_id, speaker_uuid, payload.display_name)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/projects/{project_id}/speakers/{speaker_uuid}/voice")
def update_project_speaker_voice(
    project_id: str,
    speaker_uuid: str,
    payload: SpeakerVoiceRequest,
    db: Session = Depends(get_db),
):
    try:
        return set_speaker_voice(
            db,
            project_id,
            speaker_uuid,
            voice_id=payload.voice_id,
            style=payload.style,
            speech_rate=payload.speech_rate,
            volume=payload.volume,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/projects/{project_id}/speakers/recommend-voices")
def recommend_project_speaker_voices(
    project_id: str,
    payload: RecommendVoicesRequest = RecommendVoicesRequest(),
    db: Session = Depends(get_db),
):
    dp = ensure_dubbing_project(db, project_id)
    result = recommend_voices_for_project(db, project_id, apply_to_unlocked=payload.apply_to_unlocked)
    result["state"] = build_speaker_state_payload(db, dp)
    return result


@router.post("/projects/{project_id}/speakers/{speaker_uuid}/confirm-voice")
def confirm_project_speaker_voice(
    project_id: str,
    speaker_uuid: str,
    payload: ConfirmSpeakerVoiceRequest = ConfirmSpeakerVoiceRequest(),
    db: Session = Depends(get_db),
):
    try:
        return confirm_speaker_voice(db, project_id, speaker_uuid, voice_id=payload.voice_id)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/projects/{project_id}/speakers/segments/{subtitle_segment_id}/assign")
def assign_subtitle_speaker(
    project_id: str,
    subtitle_segment_id: str,
    payload: AssignSegmentSpeakerRequest,
    db: Session = Depends(get_db),
):
    try:
        return assign_segment_speaker(db, project_id, subtitle_segment_id, payload.speaker_uuid)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/projects/{project_id}/speakers/segments/{subtitle_segment_id}/voice")
def override_subtitle_voice(
    project_id: str,
    subtitle_segment_id: str,
    payload: SegmentVoiceOverrideRequest,
    db: Session = Depends(get_db),
):
    try:
        return set_segment_voice_override(db, project_id, subtitle_segment_id, payload.voice_id)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/projects/{project_id}/speakers/audio-sample")
def stream_speaker_sample(
    project_id: str,
    start_s: float = Query(..., ge=0.0),
    end_s: float = Query(..., gt=0.0),
    db: Session = Depends(get_db),
):
    if end_s <= start_s:
        raise HTTPException(status_code=400, detail="end_s phải lớn hơn start_s.")
    src = resolve_project_audio_source(db, project_id)
    if not src:
        raise HTTPException(status_code=404, detail="Không tìm thấy nguồn âm thanh gốc.")
    try:
        wav_bytes = stream_audio_sample_wav_bytes(src, start_s, end_s)
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"Cache-Control": "private, max-age=300"},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/speakers/jobs/{job_id}/cancel")
def cancel_speaker_job(job_id: str):
    res = speaker_job_manager.cancel_job(job_id)
    if not res:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ phân tích người nói.")
    return res


@router.get("/speakers/jobs/{job_id}/events")
async def speaker_job_events(job_id: str, request: Request):
    from app.database import session_scope

    with session_scope() as db:
        job = db.get(SpeakerJob, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ phân tích người nói.")
        initial = _serialize_speaker_job(job)

    loop = asyncio.get_running_loop()
    queue = job_event_bus.subscribe(job_id, loop)

    async def event_generator():
        try:
            yield {"event": "speaker_snapshot", "data": format_sse_data(initial)}
            if initial.get("state") in {"COMPLETED", "FAILED", "CANCELLED"}:
                return
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield {"event": item.get("event", "speaker_progress"), "data": format_sse_data(item)}
                    if isinstance(item, dict) and item.get("state") in {"COMPLETED", "FAILED", "CANCELLED"}:
                        break
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "{}"}
        finally:
            job_event_bus.unsubscribe(job_id, queue)

    return EventSourceResponse(event_generator())
