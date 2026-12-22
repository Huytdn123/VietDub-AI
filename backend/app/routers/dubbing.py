"""REST + SSE router for Local TTS engines, worker controls, voices, speaker mapping, and dubbing pipeline."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session
from sse_starlette.sse import EventSourceResponse

from app.config import get_settings
from app.database import get_db
from app.media.dubbing_audio import (
    export_dubbed_audio_file,
    export_dubbed_video_mp4,
)
from app.media.ffmpeg import burn_in_subtitles, mux_soft_subtitles, probe_media
from app.media.subtitle_io import extract_tight_ocr_roi_fallback, format_ass, format_srt
from app.models import DubbingJob, DubbingProject, DubbingSegment, DubbingSegmentState, DubbingSpeaker, ExportJob, MediaFile, Project, SubtitleSegment, SubtitleTrack
from app.services.dubbing_mode_service import (
    clear_mode_synced_audio,
    ensure_mode_segment_states,
    get_mode_mixed_path,
    normalize_mode,
    reset_mode_dubbing,
    summarize_mode_state,
)
from app.pipeline.dubbing_worker import dubbing_job_manager
from app.pipeline.speaker_worker import speaker_job_manager
from app.pipeline.events import format_sse_data, job_event_bus
from app.providers.tts import DEFAULT_LOCAL_TTS_ENGINE, DEFAULT_LOCAL_TTS_PRECISION, get_tts_provider, list_tts_providers
from app.providers.tts.base import LocalTTSProviderError
from app.providers.tts.local_tts_manager import PROFILE_PRESETS, local_tts_manager
from app.providers.tts.voice_registry import (
    create_cloned_voice,
    delete_cloned_voice,
    list_all_voices,
    resolve_project_dubbing_paths,
    resolve_shared_preview_dir,
    resolve_voice_execution_params,
    set_voice_hidden,
    update_voice_metadata,
)
from app.providers.tts.windows_installer import inspect_windows_environment, install_local_tts_engine
from app.security.validators import ValidationError, resolve_safe_path, sanitize_filename
from app.services.dubbing_service import (
    DEFAULT_MIX_SETTINGS,
    ai_smart_map_speaker_voices,
    apply_ai_smart_mappings,
    auto_assign_speaker_voices,
    build_dubbing_state_payload,
    clear_project_cache,
    ensure_dubbing_project,
    get_project_cache_stats,
    serialize_dubbing_job,
    serialize_dubbing_segment,
    sync_subtitles_to_dubbing,
    update_speaker_mapping,
)
from app.services.log_service import add_processing_log
from app.services.settings_service import get_app_config, update_app_config

router = APIRouter(prefix="/api", tags=["dubbing-local-tts"])


class EngineInstallRequest(BaseModel):
    precision: Literal["int8", "fp32"] = "int8"
    download_model: bool = True


class WorkerLoadRequest(BaseModel):
    engine_id: Literal["vieneu"] = "vieneu"
    precision: Literal["int8", "fp32"] = "int8"


class WorkerProfileRequest(BaseModel):
    resource_profile: Optional[Literal["eco", "balanced", "performance"]] = None
    cpu_threads: Optional[int] = Field(default=None, ge=1, le=16)
    ram_pause_threshold_mb: Optional[int] = Field(default=None, ge=512, le=8192)
    pause_during_heavy_export: Optional[bool] = None
    models_cache_dir: Optional[str] = Field(default=None, max_length=512)


class VoicePreviewRequest(BaseModel):
    provider_id: Literal["vieneu"] = "vieneu"
    voice_id: str = Field(min_length=1, max_length=128)
    project_id: Optional[str] = None
    text: str = Field(
        default="Xin chào, đây là giọng đọc tiếng Việt chạy hoàn toàn cục bộ trên máy tính.",
        min_length=1,
        max_length=500,
    )
    precision: Optional[Literal["int8", "fp32"]] = None


class SpeakerVoiceAssignRequest(BaseModel):
    provider_id: Optional[Literal["vieneu"]] = None
    model_id: Optional[str] = Field(default=None, max_length=128)
    voice_id: Optional[str] = Field(default=None, max_length=128)
    style: Optional[str] = Field(default=None, max_length=32)
    speech_rate: Optional[float] = Field(default=None, ge=0.75, le=1.5)
    volume: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    notes: Optional[str] = Field(default=None, max_length=500)


class VoiceMetadataUpdateRequest(BaseModel):
    description: Optional[str] = Field(default=None, max_length=500)
    gender: Optional[str] = Field(default=None, max_length=32)
    accent: Optional[str] = Field(default=None, max_length=64)
    age_group: Optional[str] = Field(default=None, max_length=32)
    voice_tone: Optional[List[str]] = None
    style: Optional[List[str]] = None


class AiSmartMapRequest(BaseModel):
    separate_speakers: bool = True
    force_refresh: bool = False


class AiSmartMapApplyRequest(BaseModel):
    mappings: List[Dict[str, Any]] = Field(default_factory=list)
    overwrite_manual: bool = False


class DubbingSettingsUpdateRequest(BaseModel):
    provider: Optional[Literal["vieneu"]] = None
    precision: Optional[Literal["int8", "fp32"]] = None
    default_voice_id: Optional[str] = Field(default=None, max_length=128)
    default_style: Optional[str] = Field(default=None, max_length=32)
    default_speech_rate: Optional[float] = Field(default=None, ge=0.75, le=1.5)
    mode: Optional[Literal["single_voice", "multi_speaker"]] = None
    track_id: Optional[str] = None
    mix_settings: Optional[Dict[str, Any]] = None
    clear_legacy_warning: bool = False


class DubbingGenerateRequest(BaseModel):
    mode: Optional[Literal["single_voice", "multi_speaker"]] = None
    segment_ids: List[str] = Field(default_factory=list)
    speaker_key: Optional[str] = None
    force_regenerate: bool = False


class DubbingMixRequest(BaseModel):
    mode: Optional[Literal["single_voice", "multi_speaker"]] = None


class DubbingSegmentUpdateRequest(BaseModel):
    mode: Optional[Literal["single_voice", "multi_speaker"]] = None
    offset_ms: Optional[int] = Field(default=None, ge=-10000, le=10000)
    volume: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    playback_rate: Optional[float] = Field(default=None, ge=0.75, le=1.5)
    rate_locked: Optional[bool] = None
    style: Optional[str] = Field(default=None, max_length=32)
    emotion: Optional[str] = Field(default=None, max_length=32)
    spoken_text: Optional[str] = Field(default=None, max_length=2000)
    generation_status: Optional[Literal["PENDING", "SKIPPED"]] = None


class DubbingExportRequest(BaseModel):
    mode: Literal["single_voice", "multi_speaker"] = "single_voice"
    format: Literal["mp4", "wav", "m4a", "mp3"] = "mp4"
    output_filename: Optional[str] = Field(default=None, max_length=180)
    keep_original_audio_track: bool = True
    include_subtitles: Literal["none", "soft", "burn_in"] = "none"
    subtitle_content_mode: Literal["vietnamese", "original", "bilingual"] = "vietnamese"
    bilingual_order: Literal["translated_first", "original_first"] = "translated_first"


class AutoAssignVoicesRequest(BaseModel):
    provider_id: Optional[Literal["vieneu"]] = None
    preferred_accent: Optional[Literal["Bắc", "Trung", "Nam"]] = None


def _apply_local_cfg_to_manager(db: Session) -> Dict[str, Any]:
    app_cfg = get_app_config(db)
    local_cfg = app_cfg.get("local_tts") or {}
    local_tts_manager.apply_settings(
        resource_profile=local_cfg.get("resource_profile"),
        cpu_threads=local_cfg.get("cpu_threads"),
        ram_pause_threshold_mb=local_cfg.get("ram_pause_threshold_mb"),
        pause_during_heavy_export=local_cfg.get("pause_during_heavy_export"),
        models_cache_dir=local_cfg.get("models_cache_dir") or None,
    )
    return local_cfg


@router.get("/dubbing/engines")
def list_engines(db: Session = Depends(get_db)):
    local_cfg = _apply_local_cfg_to_manager(db)
    default_engine = str(local_cfg.get("default_engine") or DEFAULT_LOCAL_TTS_ENGINE)
    engines = []
    for prov in list_tts_providers():
        info = prov.get_model_info().to_dict()
        st = prov.get_engine_status().to_dict()
        engines.append({
            **info,
            "is_default": prov.engine_id == default_engine,
            "status": st,
        })
    return {
        "default_engine": default_engine,
        "default_precision": str(local_cfg.get("precision") or DEFAULT_LOCAL_TTS_PRECISION),
        "engines": engines,
        "resource_profiles": PROFILE_PRESETS,
    }


@router.get("/dubbing/engines/status")
def get_engines_status(
    refresh: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    local_cfg = _apply_local_cfg_to_manager(db)
    env = inspect_windows_environment(
        Path(local_cfg["models_cache_dir"]) if local_cfg.get("models_cache_dir") else None,
        force_refresh=refresh,
    )
    return {
        "default_engine": str(local_cfg.get("default_engine") or DEFAULT_LOCAL_TTS_ENGINE),
        "worker": local_tts_manager.get_status(),
        "environment": env,
        "engines": {prov.engine_id: prov.get_engine_status().to_dict() for prov in list_tts_providers()},
    }


@router.post("/dubbing/engines/{engine_id}/install")
def install_engine(
    engine_id: str,
    payload: EngineInstallRequest = EngineInstallRequest(),
    db: Session = Depends(get_db),
):
    local_cfg = _apply_local_cfg_to_manager(db)
    cache_dir = Path(local_cfg["models_cache_dir"]) if local_cfg.get("models_cache_dir") else None
    try:
        prov = get_tts_provider(engine_id)
        env = install_local_tts_engine(
            prov.engine_id,
            precision=payload.precision,
            download_model=payload.download_model,
            models_cache_dir=cache_dir,
        )
        add_processing_log("DUBBING", f"Đã cài đặt/tải model Local TTS engine '{engine_id}'.", "INFO", db=db)
        return {"ok": True, "engine_id": engine_id, "environment": env}
    except (ValueError, LocalTTSProviderError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/dubbing/engines/{engine_id}/test")
def test_engine(engine_id: str, db: Session = Depends(get_db)):
    local_cfg = _apply_local_cfg_to_manager(db)
    try:
        prov = get_tts_provider(engine_id)
        st = prov.get_engine_status()
        if not st.installed:
            return {
                "ok": False,
                "engine_id": engine_id,
                "message": f"Engine '{engine_id}' chưa được cài trong backend/.venv_tts.",
                "status": st.to_dict(),
            }
        preview_dir = resolve_shared_preview_dir()
        test_wav = resolve_safe_path(preview_dir, f"engine_test_{engine_id}.wav")
        prec = str(local_cfg.get("precision") or "int8") if engine_id == "vieneu" else "fp32"
        res = prov.synthesize(
            "Xin chào, hệ thống lồng tiếng cục bộ đang hoạt động bình thường.",
            test_wav,
            precision=prec,
            extra_params={"task_id": f"test_{engine_id}", "allow_during_export": True},
        )
        return {
            "ok": res.ok,
            "engine_id": engine_id,
            "message": "Kiểm tra engine thành công!" if res.ok else (res.error.message if res.error else "Thất bại"),
            "duration_seconds": res.duration_seconds,
            "sample_rate": res.sample_rate,
            "preview_url": f"/api/dubbing/voices/previews/{test_wav.name}" if res.ok else None,
            "metadata": res.generation_metadata,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/dubbing/worker/status")
def get_worker_status(db: Session = Depends(get_db)):
    _apply_local_cfg_to_manager(db)
    return {
        "worker": local_tts_manager.get_status(),
        "dubbing_job_active": dubbing_job_manager.has_active_jobs(),
    }


@router.post("/dubbing/worker/start")
def start_worker(db: Session = Depends(get_db)):
    _apply_local_cfg_to_manager(db)
    try:
        return local_tts_manager.start_worker()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/dubbing/worker/stop")
def stop_worker():
    return local_tts_manager.stop_worker()


@router.post("/dubbing/worker/load")
def load_worker_model(payload: WorkerLoadRequest, db: Session = Depends(get_db)):
    _apply_local_cfg_to_manager(db)
    try:
        return local_tts_manager.load_model(payload.engine_id, payload.precision)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/dubbing/worker/unload")
def unload_worker_model():
    return local_tts_manager.unload_model()


@router.post("/dubbing/worker/pause")
def pause_worker():
    return local_tts_manager.pause("Người dùng tạm dừng Local TTS Worker.")


@router.post("/dubbing/worker/resume")
def resume_worker():
    return local_tts_manager.resume()


@router.post("/dubbing/worker/cancel")
def cancel_worker():
    cancelled = local_tts_manager.cancel_current()
    return {"ok": True, "cancelled": cancelled, "worker": local_tts_manager.get_status()}


@router.post("/dubbing/worker/profile")
def update_worker_profile(payload: WorkerProfileRequest, db: Session = Depends(get_db)):
    updates = payload.model_dump(exclude_none=True)
    if updates.get("resource_profile") in PROFILE_PRESETS and "cpu_threads" not in updates:
        updates["cpu_threads"] = PROFILE_PRESETS[updates["resource_profile"]]["cpu_threads"]
        updates["ram_pause_threshold_mb"] = PROFILE_PRESETS[updates["resource_profile"]]["ram_pause_threshold_mb"]
    try:
        update_app_config(db, {"local_tts": updates})
        status = local_tts_manager.apply_settings(**updates)
        return {"ok": True, "worker": status}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/dubbing/voices")
def get_voices(
    provider_id: Optional[str] = Query(default=None),
    project_id: Optional[str] = Query(default=None),
    include_disabled: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    _apply_local_cfg_to_manager(db)
    return list_all_voices(db, provider_id=provider_id, project_id=project_id, include_disabled=include_disabled)


@router.post("/dubbing/voices/preview")
def preview_voice(payload: VoicePreviewRequest, db: Session = Depends(get_db)):
    local_cfg = _apply_local_cfg_to_manager(db)
    preview_dir = resolve_shared_preview_dir()
    h = hashlib.sha256(
        f"{payload.provider_id}|{payload.voice_id}|{payload.text}|{payload.precision or ''}".encode("utf-8")
    ).hexdigest()[:16]
    out_wav = resolve_safe_path(preview_dir, f"preview_{payload.provider_id}_{h}.wav")
    if out_wav.is_file() and out_wav.stat().st_size > 44:
        return {
            "ok": True,
            "voice_id": payload.voice_id,
            "provider_id": payload.provider_id,
            "preview_url": f"/api/dubbing/voices/previews/{out_wav.name}",
            "cached": True,
        }

    try:
        exec_params = resolve_voice_execution_params(
            db,
            provider_id=payload.provider_id,
            voice_id=payload.voice_id,
            project_id=payload.project_id or "",
        )
        prov = get_tts_provider(exec_params["provider_id"])
        prec = payload.precision or str(local_cfg.get("precision") or "int8")
        res = prov.synthesize(
            payload.text,
            out_wav,
            voice_id=exec_params["voice_id"],
            reference_audio_path=exec_params.get("reference_audio_path"),
            precision=prec if prov.engine_id == "vieneu" else "fp32",
            extra_params={
                "task_id": f"preview_{h}",
                "latent_path": exec_params.get("latent_path"),
                "allow_during_export": True,
            },
        )
        if not res.ok:
            raise HTTPException(status_code=400, detail=res.error.message if res.error else "Không thể tạo mẫu nghe thử.")
        return {
            "ok": True,
            "voice_id": payload.voice_id,
            "provider_id": exec_params["provider_id"],
            "duration_seconds": res.duration_seconds,
            "sample_rate": res.sample_rate,
            "preview_url": f"/api/dubbing/voices/previews/{out_wav.name}",
            "cached": False,
        }
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/dubbing/voices/previews/{filename}")
def stream_voice_preview(filename: str):
    preview_dir = resolve_shared_preview_dir()
    safe_name = sanitize_filename(filename, fallback="preview.wav")
    target = resolve_safe_path(preview_dir, safe_name)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file nghe thử.")
    return FileResponse(path=str(target), media_type="audio/wav", filename=safe_name)


@router.post("/dubbing/voices/clone")
async def clone_voice_endpoint(
    project_id: str = Form(...),
    display_name: str = Form(...),
    provider_id: Literal["vieneu"] = Form("vieneu"),
    gender: Optional[str] = Form(None),
    accent: Optional[str] = Form(None),
    clip_start_sec: Optional[float] = Form(None),
    clip_end_sec: Optional[float] = Form(None),
    allow_global_reuse: bool = Form(False),
    denoise: bool = Form(True),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not db.get(Project, project_id):
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    _apply_local_cfg_to_manager(db)
    raw_bytes = await file.read()
    try:
        profile = create_cloned_voice(
            db,
            project_id=project_id,
            provider_id=provider_id,
            display_name=display_name,
            upload_filename=file.filename or "reference.wav",
            audio_bytes=raw_bytes,
            gender=gender,
            accent=accent,
            clip_start_sec=clip_start_sec,
            clip_end_sec=clip_end_sec,
            allow_global_reuse=allow_global_reuse,
            denoise=denoise,
        )
        add_processing_log("DUBBING", f"Đã tạo giọng clone nội bộ '{profile['display_name']}' ({provider_id}).", "INFO", project_id, db=db)
        return {"ok": True, "voice": profile}
    except (ValidationError, LocalTTSProviderError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.delete("/dubbing/voices/{voice_id}")
def remove_voice(
    voice_id: str,
    force: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    try:
        res = delete_cloned_voice(db, voice_id, force=force)
        if res.get("requires_confirmation"):
            raise HTTPException(status_code=409, detail=res)
        return res
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/dubbing/voices/{voice_id}/metadata")
def update_voice_meta_endpoint(
    voice_id: str,
    payload: VoiceMetadataUpdateRequest,
    db: Session = Depends(get_db),
):
    return update_voice_metadata(
        db,
        voice_id,
        description=payload.description,
        gender=payload.gender,
        accent=payload.accent,
        age_group=payload.age_group,
        voice_tone=payload.voice_tone,
        style=payload.style,
    )


@router.post("/dubbing/voices/{voice_id}/hide")
def hide_voice_endpoint(voice_id: str, db: Session = Depends(get_db)):
    return set_voice_hidden(db, voice_id, True)


@router.post("/dubbing/voices/{voice_id}/restore")
def restore_voice_endpoint(voice_id: str, db: Session = Depends(get_db)):
    return set_voice_hidden(db, voice_id, False)


@router.post("/dubbing/speakers/{speaker_id}/voice")
def assign_speaker_voice(
    speaker_id: str,
    payload: SpeakerVoiceAssignRequest,
    db: Session = Depends(get_db),
):
    try:
        return update_speaker_mapping(
            db,
            speaker_row_id=speaker_id,
            provider_id=payload.provider_id,
            model_id=payload.model_id,
            voice_id=payload.voice_id,
            style=payload.style,
            speech_rate=payload.speech_rate,
            volume=payload.volume,
            notes=payload.notes,
        )
    except (ValidationError, LocalTTSProviderError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/projects/{project_id}/dubbing/summary")
def get_project_dubbing_summary(
    project_id: str,
    mode: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    """Lightweight read-only per-mode dubbing summary for SubtitleEditor."""
    dp = db.scalar(select(DubbingProject).where(DubbingProject.project_id == project_id))
    if not dp:
        return {
            "exists": False,
            "mode": normalize_mode(mode),
            "has_any_dubbed_audio": False,
            "mixed_audio_available": False,
            "mixed_single_audio_available": False,
            "mixed_multi_audio_available": False,
            "source_mode": "vocal_removed_bg",
            "counts": {"total": 0, "completed": 0, "cached": 0, "pending": 0, "failed": 0},
            "dubbed_subtitle_segment_ids": [],
        }
    target_mode = normalize_mode(mode, dp.mode)
    rows = db.execute(
        select(
            DubbingSegmentState.subtitle_segment_id,
            DubbingSegmentState.generation_status,
            DubbingSegmentState.synced_audio_path,
            DubbingSegmentState.audio_asset_path,
        ).where(
            DubbingSegmentState.dubbing_project_id == dp.id,
            DubbingSegmentState.mode == target_mode,
        )
    ).all()
    if not rows and target_mode == "single_voice":
        rows = db.execute(
            select(
                DubbingSegment.subtitle_segment_id,
                DubbingSegment.generation_status,
                DubbingSegment.synced_audio_path,
                DubbingSegment.audio_asset_path,
            ).where(DubbingSegment.dubbing_project_id == dp.id)
        ).all()
    counts = {
        "total": len(rows),
        "completed": 0,
        "cached": 0,
        "pending": 0,
        "failed": 0,
    }
    has_any_dubbed_audio = False
    dubbed_subtitle_segment_ids: List[str] = []
    for sub_seg_id, st, synced_p, raw_p in rows:
        if st in {"COMPLETED", "SYNCED"}:
            counts["completed"] += 1
            if synced_p or raw_p:
                has_any_dubbed_audio = True
                if sub_seg_id:
                    dubbed_subtitle_segment_ids.append(sub_seg_id)
        elif st == "CACHED":
            counts["cached"] += 1
            if (synced_p and Path(synced_p).is_file()) or (raw_p and Path(raw_p).is_file()):
                has_any_dubbed_audio = True
                if sub_seg_id:
                    dubbed_subtitle_segment_ids.append(sub_seg_id)
        elif st == "PENDING":
            counts["pending"] += 1
        elif st == "FAILED":
            counts["failed"] += 1

    mix_cfg = dict(DEFAULT_MIX_SETTINGS)
    try:
        parsed_mix = json.loads(dp.mix_settings_json or "{}")
        if isinstance(parsed_mix, dict):
            mix_cfg.update(parsed_mix)
    except Exception:
        pass
    single_p = get_mode_mixed_path(dp, "single_voice")
    multi_p = get_mode_mixed_path(dp, "multi_speaker")
    active_p = single_p if target_mode == "single_voice" else multi_p
    mixed_available = bool(has_any_dubbed_audio and active_p is not None and active_p.is_file())
    return {
        "exists": True,
        "mode": target_mode,
        "has_any_dubbed_audio": has_any_dubbed_audio,
        "mixed_audio_available": mixed_available,
        "mixed_single_audio_available": bool(single_p is not None and single_p.is_file()),
        "mixed_multi_audio_available": bool(multi_p is not None and multi_p.is_file()),
        "source_mode": str(mix_cfg.get("source_mode") or "vocal_removed_bg"),
        "counts": counts,
        "dubbed_subtitle_segment_ids": dubbed_subtitle_segment_ids,
    }


@router.get("/projects/{project_id}/dubbing")
def get_project_dubbing(
    project_id: str,
    track_id: Optional[str] = Query(default=None),
    mode: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    _apply_local_cfg_to_manager(db)
    try:
        dp = ensure_dubbing_project(db, project_id, track_id=track_id, skip_sync_if_unchanged=True)
        return build_dubbing_state_payload(db, dp, mode=mode)
    except ValidationError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/projects/{project_id}/dubbing/sync")
def sync_project_dubbing(
    project_id: str,
    mode: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    dp = ensure_dubbing_project(db, project_id)
    sync_subtitles_to_dubbing(db, dp)
    return build_dubbing_state_payload(db, dp, mode=mode)


@router.post("/projects/{project_id}/dubbing/auto-assign-voices")
def auto_assign_project_voices(
    project_id: str,
    payload: AutoAssignVoicesRequest = AutoAssignVoicesRequest(),
    db: Session = Depends(get_db),
):
    try:
        return auto_assign_speaker_voices(
            db,
            project_id,
            provider_id=payload.provider_id,
            preferred_accent=payload.preferred_accent,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/projects/{project_id}/dubbing/ai-smart-map")
def ai_smart_map_project_voices(
    project_id: str,
    payload: AiSmartMapRequest = AiSmartMapRequest(),
    db: Session = Depends(get_db),
):
    try:
        return ai_smart_map_speaker_voices(
            db,
            project_id,
            separate_speakers=payload.separate_speakers,
            force_refresh=payload.force_refresh,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/projects/{project_id}/dubbing/ai-smart-map/apply")
def apply_ai_smart_map_project_voices(
    project_id: str,
    payload: AiSmartMapApplyRequest,
    db: Session = Depends(get_db),
):
    try:
        return apply_ai_smart_mappings(
            db,
            project_id,
            payload.mappings,
            overwrite_manual=payload.overwrite_manual,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/projects/{project_id}/dubbing/settings")
def update_project_dubbing_settings(
    project_id: str,
    payload: DubbingSettingsUpdateRequest,
    db: Session = Depends(get_db),
):
    dp = ensure_dubbing_project(db, project_id, track_id=payload.track_id)
    if payload.provider is not None:
        dp.provider = payload.provider
        prec = payload.precision or "int8"
        dp.model_id = f"v3-turbo-{prec}"
    elif payload.precision is not None and dp.provider == "vieneu":
        dp.model_id = f"v3-turbo-{payload.precision}"
    if payload.default_voice_id is not None:
        dp.default_voice_id = payload.default_voice_id.strip()
    if payload.default_style is not None:
        dp.default_style = payload.default_style
    if payload.default_speech_rate is not None:
        dp.default_speech_rate = float(payload.default_speech_rate)
    if payload.mode is not None:
        dp.mode = payload.mode
    if payload.clear_legacy_warning:
        dp.legacy_gemini_migrated = False
    if payload.mix_settings is not None:
        cur_mix = dict(DEFAULT_MIX_SETTINGS)
        try:
            cur_mix.update(json.loads(dp.mix_settings_json or "{}"))
        except Exception:
            pass
        cur_mix.update({k: v for k, v in payload.mix_settings.items() if v is not None})
        dp.mix_settings_json = json.dumps(cur_mix, ensure_ascii=False)

    # Propagate default provider/voice change ONLY to default_speaker (NEVER overwrite multi-speaker or locked speakers!)
    speakers = db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id)).all()
    if (
        payload.provider is not None
        or payload.default_voice_id is not None
        or payload.precision is not None
        or payload.default_speech_rate is not None
    ):
        for sp in speakers:
            is_default_row = sp.speaker_key == "default_speaker"
            is_unlocked_solo = len(speakers) == 1 and not bool(getattr(sp, "voice_locked", False))
            if is_default_row or is_unlocked_solo:
                sp.provider_id = dp.provider
                sp.model_id = dp.model_id
                sp.voice_id = dp.default_voice_id
                sp.default_style = dp.default_style
                sp.speech_rate = dp.default_speech_rate
                sp.voice_inconsistency_warning = None

    sync_subtitles_to_dubbing(db, dp)
    return build_dubbing_state_payload(db, dp, mode=payload.mode or dp.mode)


@router.put("/projects/{project_id}/dubbing/segments/{segment_id}")
def update_dubbing_segment(
    project_id: str,
    segment_id: str,
    payload: DubbingSegmentUpdateRequest,
    db: Session = Depends(get_db),
):
    from app.services.prosody_service import EMOTION_PRESETS, parse_segment_prosody

    dp = ensure_dubbing_project(db, project_id)
    seg = db.get(DubbingSegment, segment_id)
    if not seg or seg.dubbing_project_id != dp.id:
        raise HTTPException(status_code=404, detail="Không tìm thấy phân đoạn lồng tiếng.")
    target_mode = normalize_mode(payload.mode, dp.mode)
    st_row = db.scalar(
        select(DubbingSegmentState).where(
            DubbingSegmentState.dubbing_project_id == dp.id,
            DubbingSegmentState.subtitle_segment_id == seg.subtitle_segment_id,
            DubbingSegmentState.mode == target_mode,
        )
    )
    if payload.offset_ms is not None:
        if st_row:
            st_row.offset_ms = payload.offset_ms
        if target_mode == "single_voice":
            seg.offset_ms = payload.offset_ms
    if payload.volume is not None:
        if st_row:
            st_row.volume = payload.volume
        if target_mode == "single_voice":
            seg.volume = payload.volume
    if payload.playback_rate is not None:
        if st_row:
            st_row.playback_rate = payload.playback_rate
        if target_mode == "single_voice":
            seg.playback_rate = payload.playback_rate
    if payload.rate_locked is not None:
        if st_row:
            st_row.rate_locked = payload.rate_locked
        if target_mode == "single_voice":
            seg.rate_locked = payload.rate_locked
    if payload.style is not None:
        if st_row:
            st_row.style = payload.style
        if target_mode == "single_voice":
            seg.style = payload.style
    if payload.emotion is not None or payload.spoken_text is not None:
        cur_pros = parse_segment_prosody(seg.prosody_json, seg.translated_text)
        if payload.emotion is not None:
            emo = payload.emotion.strip().lower()
            if emo in EMOTION_PRESETS:
                preset = EMOTION_PRESETS[emo]
                cur_pros["emotion"] = emo
                cur_pros["emotion_vi"] = preset["label_vi"]
                cur_pros["temperature"] = preset["temperature"]
                cur_pros["top_k"] = preset["top_k"]
                cur_pros["top_p"] = preset["top_p"]
                cur_pros["pitch_semitones"] = preset["pitch_bias"]
                cur_pros["delivery_rate"] = preset["rate_bias"]
                cur_pros["energy_gain"] = preset["energy_bias"]
                cur_pros["source"] = "manual"
        if payload.spoken_text is not None:
            cleaned = payload.spoken_text.strip()
            if cleaned:
                cur_pros["spoken_text"] = cleaned
                cur_pros["custom_spoken"] = True
                cur_pros["source"] = "manual"
        seg.prosody_json = json.dumps(cur_pros, ensure_ascii=False)
        for st_any in db.scalars(
            select(DubbingSegmentState).where(
                DubbingSegmentState.dubbing_project_id == dp.id,
                DubbingSegmentState.subtitle_segment_id == seg.subtitle_segment_id,
            )
        ).all():
            if st_any.generation_status in {"SYNCED", "COMPLETED", "CACHED"}:
                st_any.generation_status = "PENDING"
        if seg.generation_status in {"SYNCED", "COMPLETED", "CACHED"}:
            seg.generation_status = "PENDING"
        sync_subtitles_to_dubbing(db, dp)
    if payload.generation_status is not None:
        if payload.generation_status == "SKIPPED":
            # Only remove synced file for target_mode; preserve shared cache if referenced elsewhere!
            dubbing_root = get_settings().dubbing_dir.resolve()
            if st_row and st_row.synced_audio_path:
                try:
                    p = Path(st_row.synced_audio_path).resolve()
                    if p.is_relative_to(dubbing_root) and p.is_file():
                        p.unlink(missing_ok=True)
                except Exception:
                    pass
                st_row.synced_audio_path = None
                st_row.audio_duration_ms = None
                st_row.error_message = None
            if target_mode == "single_voice":
                seg.synced_audio_path = None
                seg.audio_duration_ms = None
                seg.error_message = None
                seg.generation_status = "SKIPPED"
        elif target_mode == "single_voice":
            seg.generation_status = payload.generation_status
        if st_row:
            st_row.generation_status = payload.generation_status
    db.flush()
    return serialize_dubbing_segment(seg, mode_state=st_row, mode=target_mode)


@router.post("/projects/{project_id}/dubbing/generate")
def generate_project_dubbing(
    project_id: str,
    payload: DubbingGenerateRequest = DubbingGenerateRequest(),
    db: Session = Depends(get_db),
):
    local_cfg = _apply_local_cfg_to_manager(db)
    dp = ensure_dubbing_project(db, project_id)

    active = db.scalar(
        select(DubbingJob).where(
            DubbingJob.project_id == project_id,
            DubbingJob.state.in_(["PENDING", "RUNNING", "PROCESSING"]),
        )
    )
    if speaker_job_manager.has_active_jobs():
        raise HTTPException(
            status_code=409,
            detail="Đang chạy phân tích người nói (chỉ âm thanh) — vui lòng chờ hoàn tất trước khi tạo giọng đọc để bảo vệ RAM.",
        )
    if active:
        raise HTTPException(status_code=409, detail="Dự án đang có tác vụ tạo giọng đọc Local TTS chạy nền.")

    if local_cfg.get("pause_during_heavy_export", True):
        active_export = db.scalar(
            select(ExportJob).where(ExportJob.state.in_(["PENDING", "RUNNING", "PROCESSING"]))
        )
        if active_export:
            raise HTTPException(
                status_code=409,
                detail="Đang có tác vụ xuất Video FFmpeg nặng chạy nền — tạm hoãn chạy Local TTS đồng thời để bảo vệ CPU/RAM.",
            )

    ram_threshold = int(local_cfg.get("ram_pause_threshold_mb", 2048))
    worker_stat = local_tts_manager.get_status()
    avail_ram = float(worker_stat.get("system_ram_available_mb") or 0)
    if avail_ram > 0 and avail_ram < ram_threshold:
        raise HTTPException(
            status_code=429,
            detail=f"RAM trống thấp ({avail_ram:.0f} MB < {ram_threshold} MB) — vui lòng giải phóng RAM hoặc dừng tác vụ khác trước khi tạo lồng tiếng.",
        )

    # Clear inconsistency warning when regenerating whole speaker track
    if payload.speaker_key and payload.force_regenerate:
        sp = db.scalar(
            select(DubbingSpeaker).where(
                DubbingSpeaker.dubbing_project_id == dp.id,
                DubbingSpeaker.speaker_key == payload.speaker_key,
            )
        )
        if sp:
            sp.voice_inconsistency_warning = None

    target_mode = normalize_mode(payload.mode, dp.mode)
    # Immediately reflect queued/processing state on existing mode rows so UI updates on frame 0
    target_seg_ids = set(payload.segment_ids or [])
    if target_seg_ids or payload.force_regenerate or payload.speaker_key:
        seg_rows = list(
            db.scalars(
                select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)
            ).all()
        )
        st_rows_by_sub = {
            st.subtitle_segment_id: st
            for st in db.scalars(
                select(DubbingSegmentState).where(
                    DubbingSegmentState.dubbing_project_id == dp.id,
                    DubbingSegmentState.mode == target_mode,
                )
            ).all()
        }
        next_status = "PROCESSING" if len(target_seg_ids) == 1 else "PENDING"
        for seg_r in seg_rows:
            st_r = st_rows_by_sub.get(seg_r.subtitle_segment_id)
            if not st_r:
                continue
            if not (seg_r.translated_text or "").strip():
                continue
            if target_seg_ids and seg_r.id not in target_seg_ids:
                continue
            if not target_seg_ids and st_r.generation_status == "SKIPPED":
                continue
            if payload.speaker_key:
                spk_k = (seg_r.speaker_id or "").strip() or "default_speaker"
                if spk_k != payload.speaker_key:
                    continue
            st_r.generation_status = next_status
            st_r.error_message = None
            if target_mode == "single_voice":
                seg_r.generation_status = next_status
                seg_r.error_message = None

    job_opts = payload.model_dump()
    job_opts["mode"] = target_mode
    job = DubbingJob(
        dubbing_project_id=dp.id,
        project_id=project_id,
        job_type="generate",
        state="PENDING",
        progress_percent=0.0,
        current_step_message=f"Đã đưa tác vụ Local TTS [{'1 giọng' if target_mode == 'single_voice' else 'Đa giọng'}] vào hàng đợi...",
        options_json=json.dumps(job_opts, ensure_ascii=False),
    )
    db.add(job)
    db.flush()
    job_id = job.id
    out = serialize_dubbing_job(job)
    db.commit()

    dubbing_job_manager.start_job(job_id)
    return out


@router.post("/projects/{project_id}/dubbing/segments/{segment_id}/retry")
def retry_dubbing_segment(
    project_id: str,
    segment_id: str,
    mode: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    norm_mode = normalize_mode(mode) if mode else None
    return generate_project_dubbing(
        project_id,
        DubbingGenerateRequest(mode=norm_mode, segment_ids=[segment_id], force_regenerate=True),  # type: ignore[arg-type]
        db,
    )


@router.get("/projects/{project_id}/dubbing/segments/{segment_id}/audio")
def stream_segment_audio(
    project_id: str,
    segment_id: str,
    mode: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    dp = db.scalar(select(DubbingProject).where(DubbingProject.project_id == project_id))
    if not dp:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án lồng tiếng.")
    seg = db.get(DubbingSegment, segment_id)
    if not seg or seg.dubbing_project_id != dp.id:
        raise HTTPException(status_code=404, detail="Không tìm thấy phân đoạn.")

    target_mode = normalize_mode(mode, dp.mode)
    st_row = db.scalar(
        select(DubbingSegmentState).where(
            DubbingSegmentState.dubbing_project_id == dp.id,
            DubbingSegmentState.subtitle_segment_id == seg.subtitle_segment_id,
            DubbingSegmentState.mode == target_mode,
        )
    )
    proj_paths = resolve_project_dubbing_paths(project_id)
    cands = (
        (st_row.synced_audio_path, st_row.audio_asset_path)
        if st_row is not None
        else ((seg.synced_audio_path, seg.audio_asset_path) if target_mode == "single_voice" else ())
    )
    for cand in cands:
        if cand and Path(cand).is_file():
            resolved = Path(cand).resolve()
            if resolved.is_relative_to(proj_paths["root"].resolve()):
                return FileResponse(
                    path=str(resolved),
                    media_type="audio/wav",
                    filename=resolved.name,
                    headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
                )
    raise HTTPException(status_code=404, detail="Phân đoạn này chưa có file audio ở chế độ đang chọn.")


@router.post("/projects/{project_id}/dubbing/mix")
def mix_project_dubbing(
    project_id: str,
    payload: DubbingMixRequest = DubbingMixRequest(),
    db: Session = Depends(get_db),
):
    dp = ensure_dubbing_project(db, project_id)
    target_mode = normalize_mode(payload.mode, dp.mode)
    mode_states = list(
        db.scalars(
            select(DubbingSegmentState).where(
                DubbingSegmentState.dubbing_project_id == dp.id,
                DubbingSegmentState.mode == target_mode,
            )
        ).all()
    )
    dubbed_count = sum(
        1
        for s in mode_states
        if s.generation_status in {"SYNCED", "COMPLETED", "CACHED"}
        and (
            (s.synced_audio_path and Path(s.synced_audio_path).is_file())
            or (s.audio_asset_path and Path(s.audio_asset_path).is_file())
        )
    )
    mode_label = "1 giọng" if target_mode == "single_voice" else "Đa giọng"
    if dubbed_count == 0:
        raise HTTPException(
            status_code=400,
            detail=f"Chưa có câu lồng tiếng nào ở chế độ {mode_label}. Hãy bấm 'Bắt đầu lồng tiếng' ở Bước 2 trước khi trộn.",
        )

    job = DubbingJob(
        dubbing_project_id=dp.id,
        project_id=project_id,
        job_type="sync",
        state="PENDING",
        progress_percent=0.0,
        total_items=dubbed_count,
        completed_items=dubbed_count,
        current_step_message=f"Đang hòa âm {dubbed_count} câu lồng tiếng [{mode_label}] với nhạc nền FFmpeg...",
        options_json=json.dumps({"mode": target_mode}, ensure_ascii=False),
    )
    db.add(job)
    db.flush()
    out = serialize_dubbing_job(job)
    db.commit()
    dubbing_job_manager.start_job(job.id)
    return out


@router.get("/projects/{project_id}/dubbing/mixed-audio")
def stream_mixed_audio(
    project_id: str,
    mode: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    dp = db.scalar(select(DubbingProject).where(DubbingProject.project_id == project_id))
    if not dp:
        raise HTTPException(status_code=404, detail="Chưa có bản trộn audio lồng tiếng.")
    target_mode = normalize_mode(mode, dp.mode)
    mixed_p = get_mode_mixed_path(dp, target_mode)
    if mixed_p is None:
        mode_label = "1 giọng" if target_mode == "single_voice" else "Đa giọng"
        raise HTTPException(status_code=404, detail=f"Chưa có bản trộn audio cho chế độ {mode_label}.")
    proj_paths = resolve_project_dubbing_paths(project_id)
    resolved = mixed_p.resolve()
    if not resolved.is_relative_to(proj_paths["root"].resolve()) or not resolved.is_file():
        raise HTTPException(status_code=404, detail="File bản trộn audio không tồn tại.")
    no_cache_headers = {"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"}
    if resolved.suffix.lower() == ".m4a":
        return FileResponse(path=str(resolved), media_type="audio/mp4", filename=resolved.name, headers=no_cache_headers)
    return FileResponse(path=str(resolved), media_type="audio/wav", filename=resolved.name, headers=no_cache_headers)


@router.delete("/projects/{project_id}/dubbing/mode-synced")
def delete_mode_synced_audio(
    project_id: str,
    mode: Literal["single_voice", "multi_speaker"] = Query(...),
    db: Session = Depends(get_db),
):
    dp = ensure_dubbing_project(db, project_id)
    return clear_mode_synced_audio(db, dp, mode)


@router.delete("/projects/{project_id}/dubbing/mode")
def delete_mode_dubbing(
    project_id: str,
    mode: Literal["single_voice", "multi_speaker"] = Query(...),
    db: Session = Depends(get_db),
):
    dp = ensure_dubbing_project(db, project_id)
    active = db.scalar(
        select(DubbingJob).where(
            DubbingJob.project_id == project_id,
            DubbingJob.state.in_(["PENDING", "RUNNING", "PROCESSING"]),
        )
    )
    if active:
        raise HTTPException(
            status_code=409,
            detail="Đang có tác vụ lồng tiếng chạy nền — vui lòng dừng hoặc hủy trước khi xóa bản lồng tiếng.",
        )
    res = reset_mode_dubbing(db, dp, mode)
    mode_label = "1 giọng" if mode == "single_voice" else "Đa giọng"
    add_processing_log(
        "DUBBING",
        f"Đã xóa sạch bản lồng tiếng [{mode_label}] ({res['removed_files']} file đồng bộ/trộn, {res['removed_cache_files']} file cache, giải phóng {res['freed_mb']} MB).",
        "INFO",
        project_id,
        db=db,
    )
    db.commit()
    return res


@router.post("/projects/{project_id}/dubbing/export")
def export_project_dubbing(
    project_id: str,
    payload: DubbingExportRequest = DubbingExportRequest(),
    db: Session = Depends(get_db),
):
    dp = ensure_dubbing_project(db, project_id)
    export_mode = normalize_mode(payload.mode)
    mixed_p = get_mode_mixed_path(dp, export_mode)
    mode_label = "1 giọng" if export_mode == "single_voice" else "Đa giọng"
    if mixed_p is None or not mixed_p.is_file():
        raise HTTPException(
            status_code=400,
            detail=f"Chưa có bản trộn audio cho chế độ {mode_label}. Hãy tạo giọng đọc và trộn bản {mode_label} trước khi xuất.",
        )

    proj = db.get(Project, project_id)
    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    proj_paths = resolve_project_dubbing_paths(project_id)

    mode_suffix = "single" if export_mode == "single_voice" else "multi"
    base_stem = sanitize_filename(
        payload.output_filename or f"{proj.name if proj else 'vietdub'}_dubbed_{mode_suffix}",
        fallback=f"vietdub_dubbed_{mode_suffix}",
    )
    stem = Path(base_stem).stem or f"vietdub_dubbed_{mode_suffix}"
    ext = payload.format.lower()
    out_file = resolve_safe_path(proj_paths["exports"], f"{stem}.{ext}")

    mixed_wav = mixed_p
    temp_sub: Optional[Path] = None
    try:
        if ext == "mp4":
            if not media or not media.stored_path or not Path(media.stored_path).is_file():
                raise HTTPException(status_code=400, detail="Dự án chưa có file video gốc để ghép MP4.")
            src_video = Path(media.stored_path)
            if payload.include_subtitles in {"soft", "burn_in"}:
                track = (
                    db.get(SubtitleTrack, dp.track_id)
                    if dp.track_id
                    else db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True)))
                )
                if not track:
                    track = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id))
                segs = (
                    db.scalars(select(SubtitleSegment).where(SubtitleSegment.track_id == track.id).order_by(SubtitleSegment.segment_index)).all()
                    if track
                    else []
                )
                if not segs:
                    raise HTTPException(status_code=400, detail="Dự án chưa có câu phụ đề nào để gắn kèm video lồng tiếng.")

                settings = get_settings()
                audio_mode = "dubbed_plus_original" if payload.keep_original_audio_track else "dubbed_only"
                app_cfg = get_app_config(db)
                style_cfg = dict(app_cfg.get("ass_style") or {})
                if proj and proj.subtitle_style_json:
                    try:
                        parsed_style = json.loads(proj.subtitle_style_json or "{}")
                        if isinstance(parsed_style, dict):
                            style_cfg.update(parsed_style)
                    except Exception:
                        pass

                if payload.include_subtitles == "burn_in":
                    ass_text = format_ass(
                        segs,
                        content_mode=payload.subtitle_content_mode,
                        style_config=style_cfg,
                        play_res_x=media.width or 1920,
                        play_res_y=media.height or 1080,
                        bilingual_order=payload.bilingual_order,
                        fallback_ocr_bbox=extract_tight_ocr_roi_fallback(media),
                    )
                    temp_sub = settings.temp_dir / f"dubexp_{dp.id}.ass"
                    temp_sub.write_text(ass_text, encoding="utf-8")
                    burn_in_subtitles(
                        src_video,
                        temp_sub,
                        out_file,
                        container_format="mp4",
                        custom_audio_path=mixed_wav,
                        audio_mode=audio_mode,
                    )
                    vid_copied = False
                else:
                    srt_text = format_srt(segs, content_mode=payload.subtitle_content_mode, bilingual_order=payload.bilingual_order)
                    temp_sub = settings.temp_dir / f"dubexp_{dp.id}.srt"
                    temp_sub.write_text(srt_text, encoding="utf-8")
                    mux_soft_subtitles(
                        src_video,
                        temp_sub,
                        out_file,
                        container_format="mp4",
                        custom_audio_path=mixed_wav,
                        audio_mode=audio_mode,
                    )
                    vid_copied = True

                out_probe = probe_media(out_file, verify_subtitle_content=False)
                info = {
                    "ok": True,
                    "output_path": str(out_file),
                    "file_size_bytes": out_file.stat().st_size,
                    "video_stream_copied": vid_copied,
                    "video_codec": out_probe.video_codec,
                    "audio_tracks": [t.__dict__ for t in out_probe.audio_tracks],
                    "subtitle_tracks": [t.__dict__ for t in out_probe.subtitle_tracks],
                    "duration_seconds": out_probe.duration_seconds,
                    "include_subtitles": payload.include_subtitles,
                }
            else:
                info = export_dubbed_video_mp4(
                    source_video_path=src_video,
                    mixed_wav=mixed_wav,
                    output_path=out_file,
                    keep_original_audio_track=payload.keep_original_audio_track,
                )
        else:
            export_dubbed_audio_file(mixed_wav, out_file, fmt=ext)
            info = {
                "ok": True,
                "output_path": str(out_file),
                "file_size_bytes": out_file.stat().st_size,
            }
        add_processing_log("DUBBING", f"Đã xuất file lồng tiếng {out_file.name}.", "INFO", project_id, db=db)
        return {
            **info,
            "filename": out_file.name,
            "format": ext,
            "download_url": f"/api/projects/{project_id}/dubbing/exports/{out_file.name}",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if temp_sub and temp_sub.exists():
            temp_sub.unlink(missing_ok=True)


@router.get("/projects/{project_id}/dubbing/exports/{filename}")
def download_dubbing_export(project_id: str, filename: str):
    proj_paths = resolve_project_dubbing_paths(project_id)
    safe_name = sanitize_filename(filename, fallback="dubbed_output.mp4")
    target = resolve_safe_path(proj_paths["exports"], safe_name)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file đã xuất.")
    mime = "video/mp4" if safe_name.endswith(".mp4") else "application/octet-stream"
    return FileResponse(path=str(target), media_type=mime, filename=safe_name)


@router.get("/projects/{project_id}/dubbing/cache")
def get_dubbing_cache(project_id: str):
    return get_project_cache_stats(project_id)


@router.delete("/projects/{project_id}/dubbing/cache")
def delete_dubbing_cache(project_id: str, db: Session = Depends(get_db)):
    return clear_project_cache(db, project_id)


@router.post("/dubbing/jobs/{job_id}/pause")
def pause_dubbing_job(job_id: str):
    res = dubbing_job_manager.pause_job(job_id)
    if not res:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ lồng tiếng.")
    return res


@router.post("/dubbing/jobs/{job_id}/resume")
def resume_dubbing_job(job_id: str):
    res = dubbing_job_manager.resume_job(job_id)
    if not res:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ lồng tiếng.")
    return res


@router.post("/dubbing/jobs/{job_id}/cancel")
def cancel_dubbing_job(job_id: str):
    res = dubbing_job_manager.cancel_job(job_id)
    if not res:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ lồng tiếng.")
    return res


@router.get("/dubbing/jobs/{job_id}/events")
async def dubbing_job_events(job_id: str, request: Request):
    from app.database import session_scope

    with session_scope() as db:
        job = db.get(DubbingJob, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ lồng tiếng.")
        initial_payload = serialize_dubbing_job(job)

    loop = asyncio.get_running_loop()
    queue = job_event_bus.subscribe(job_id, loop)

    async def event_generator():
        try:
            yield {"event": "dubbing_snapshot", "data": format_sse_data(initial_payload)}
            if initial_payload.get("state") in {"COMPLETED", "FAILED", "CANCELLED"}:
                return
            while True:
                if await request.is_disconnected():
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield {"event": item.get("event", "dubbing_progress"), "data": format_sse_data(item)}
                    if isinstance(item, dict) and item.get("state") in {"COMPLETED", "FAILED", "CANCELLED"}:
                        break
                except asyncio.TimeoutError:
                    yield {"event": "ping", "data": "{}"}
        finally:
            job_event_bus.unsubscribe(job_id, queue)

    return EventSourceResponse(event_generator())
