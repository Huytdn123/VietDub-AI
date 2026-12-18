from __future__ import annotations

from email.utils import formatdate
import json
import mimetypes
import os
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.media.downloader import DownloadError, download_video_url, inspect_video_url
from app.media.ffmpeg import MediaProcessingError, probe_media
from app.media.subtitle_io import (
    detect_imported_subtitle_kind,
    has_vietnamese_diacritics,
    parse_subtitle_file,
    split_bilingual_cue_text,
)
from app.models import Job, MediaFile, ProcessingLog, Project, SubtitleSegment, SubtitleTrack, TranslationGlossary
from app.pipeline.worker import ocr_preview_manager
from app.routers.serializers import serialize_media, serialize_project_summary, serialize_segment
from app.schemas import (
    GlossaryItemCreate,
    GlossaryItemOut,
    MediaFileOut,
    OcrExtractRequest,
    ProjectCreate,
    ProjectSummaryOut,
    ProjectUpdate,
    UrlDownloadConfirmRequest,
    UrlInspectRequest,
    UrlInspectResponse,
)
from app.security.validators import (
    ValidationError,
    resolve_safe_path,
    validate_subtitle_upload,
    validate_video_upload,
)
from app.services.cleanup_service import (
    delete_project_media_files,
    is_project_deleting,
    purge_orphaned_project_storage,
    purge_project_permanently,
    register_video_stream,
    unregister_video_stream,
)
from app.services.log_service import add_processing_log
from app.services.settings_service import get_app_config

router = APIRouter(prefix="/api", tags=["projects"])


@router.get("/dashboard")
def get_dashboard(db: Session = Depends(get_db)):
    total_projects = int(db.scalar(select(func.count(Project.id))) or 0)
    completed_jobs = int(db.scalar(select(func.count(Job.id)).where(Job.state == "COMPLETED")) or 0)
    processing_jobs = int(
        db.scalar(
            select(func.count(Job.id)).where(
                Job.state.in_(["PENDING", "PROBING", "EXTRACTING", "TRANSCRIBING", "TRANSLATING", "REVIEWING", "VALIDATING", "EXPORTING"])
            )
        )
        or 0
    )
    failed_jobs = int(db.scalar(select(func.count(Job.id)).where(Job.state == "FAILED")) or 0)

    recent_projects = db.scalars(select(Project).order_by(Project.updated_at.desc()).limit(6)).all()
    recent_logs = db.scalars(select(ProcessingLog).order_by(ProcessingLog.created_at.desc()).limit(15)).all()

    return {
        "stats": {
            "total_projects": total_projects,
            "completed_jobs": completed_jobs,
            "processing_jobs": processing_jobs,
            "failed_jobs": failed_jobs,
        },
        "recent_projects": [serialize_project_summary(db, p) for p in recent_projects],
        "recent_activity": [
            {
                "id": log.id,
                "project_id": log.project_id,
                "job_id": log.job_id,
                "stage": log.stage,
                "level": log.level,
                "message": log.message,
                "created_at": log.created_at,
            }
            for log in recent_logs
        ],
    }


@router.post("/projects", response_model=ProjectSummaryOut, status_code=status.HTTP_201_CREATED)
def create_project(payload: ProjectCreate, db: Session = Depends(get_db)):
    app_cfg = get_app_config(db)
    translation_style = (
        payload.translation_style
        if ("translation_style" in payload.model_fields_set and payload.translation_style)
        else str(app_cfg.get("default_translation_style") or payload.translation_style)
    )
    project = Project(
        name=payload.name.strip(),
        description=payload.description,
        source_type=payload.source_type,
        source_url=payload.source_url,
        source_language=payload.source_language,
        target_language=payload.target_language,
        provider_mode=payload.provider_mode,
        agy_enabled=False,
        translation_style=translation_style,
        subtitle_mode=payload.subtitle_mode,
        context_summary=payload.context_summary,
        characters_json=json.dumps(payload.characters, ensure_ascii=False),
        status="draft",
    )
    db.add(project)
    db.flush()
    add_processing_log("PROJECT", f"Đã tạo dự án mới: {project.name}", "INFO", project.id, db=db)
    return serialize_project_summary(db, project)


@router.get("/projects", response_model=List[ProjectSummaryOut])
def list_projects(db: Session = Depends(get_db)):
    projects = db.scalars(select(Project).order_by(Project.updated_at.desc())).all()
    return [serialize_project_summary(db, p) for p in projects]


@router.get("/projects/{project_id}", response_model=ProjectSummaryOut)
def get_project(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    return serialize_project_summary(db, project)


@router.patch("/projects/{project_id}", response_model=ProjectSummaryOut)
def update_project(project_id: str, payload: ProjectUpdate, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    data = payload.model_dump(exclude_unset=True)
    for field in (
        "name",
        "description",
        "source_language",
        "target_language",
        "provider_mode",
        "translation_style",
        "subtitle_mode",
        "context_summary",
    ):
        if field in data:
            setattr(project, field, data[field])
    if "characters" in data:
        project.characters_json = json.dumps(data["characters"] or [], ensure_ascii=False)
    db.flush()
    return serialize_project_summary(db, project)


@router.delete("/projects/{project_id}", status_code=status.HTTP_200_OK)
def delete_project(project_id: str, db: Session = Depends(get_db)):
    settings = get_settings()
    result = purge_project_permanently(db, project_id, settings=settings)
    if not result.get("deleted"):
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    return result


def _register_probed_media(
    db: Session,
    project: Project,
    stored_path: Path,
    original_filename: str,
    mime_type: str,
) -> MediaFile:
    app_cfg = get_app_config(db)
    probe = probe_media(
        stored_path,
        verify_subtitle_content=True,
        detect_burned_in=True,
        roi_bottom_ratio=float(app_cfg.get("ocr_roi_bottom_ratio") or 0.28),
    )

    # Remove old media entry and its stored video/audio on disk when replacing
    old_media = db.scalars(select(MediaFile).where(MediaFile.project_id == project.id)).all()
    if old_media:
        delete_project_media_files(old_media, settings=get_settings(), keep_path=stored_path)
    for om in old_media:
        db.delete(om)
    db.flush()

    ocr_probe_payload = {
        "sample_texts": probe.burned_in_sample_texts,
        "avg_confidence": probe.burned_in_avg_confidence,
        "confidence_level": probe.burned_in_confidence_level,
        "detected_roi_boxes": probe.burned_in_roi_boxes,
        "ocr_status": "detected" if probe.has_burned_in_subtitles else "not_run",
        "segment_count": 0,
    }
    media = MediaFile(
        project_id=project.id,
        original_filename=original_filename,
        stored_path=str(stored_path.resolve()),
        mime_type=mime_type,
        file_size_bytes=probe.file_size_bytes,
        duration_seconds=probe.duration_seconds,
        width=probe.width,
        height=probe.height,
        fps=probe.fps,
        video_codec=probe.video_codec,
        audio_tracks_json=json.dumps([t.__dict__ for t in probe.audio_tracks], ensure_ascii=False),
        subtitle_tracks_json=json.dumps([t.__dict__ for t in probe.subtitle_tracks], ensure_ascii=False),
        detected_case=probe.detected_case,
        has_audio=probe.has_audio,
        has_embedded_subtitles=probe.has_embedded_subtitles,
        has_burned_in_subtitles=probe.has_burned_in_subtitles,
        ocr_probe_json=json.dumps(ocr_probe_payload, ensure_ascii=False),
    )
    db.add(media)
    project.status = "ready"
    db.flush()
    return media


@router.post("/projects/{project_id}/import", response_model=MediaFileOut)
def import_local_video(
    project_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    settings = get_settings()
    app_cfg = get_app_config(db)
    max_mb = int(app_cfg.get("max_upload_mb") or settings.max_upload_mb)

    try:
        safe_name = validate_video_upload(
            file.filename or "video.mp4",
            file.content_type,
            file.size,
            max_mb,
        )
        proj_dir = resolve_safe_path(settings.media_dir, project_id)
        proj_dir.mkdir(parents=True, exist_ok=True)
        dest_path = resolve_safe_path(proj_dir, safe_name)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Stream to disk in 1MB chunks to protect 16GB RAM
    max_bytes = max_mb * 1024 * 1024
    written = 0
    try:
        with dest_path.open("wb") as out_fp:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise ValidationError(f"Dung lượng file vượt quá giới hạn {max_mb} MB.")
                out_fp.write(chunk)
    except ValidationError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Không thể lưu file tải lên: {exc}") from exc

    guessed_mime, _ = mimetypes.guess_type(safe_name)
    mime = file.content_type or guessed_mime or "video/mp4"

    try:
        media = _register_probed_media(db, project, dest_path, safe_name, mime)
    except MediaProcessingError as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    add_processing_log(
        "IMPORT",
        f"Đã nhập video local '{safe_name}' ({media.duration_seconds:.1f}s, {media.detected_case}).",
        "INFO",
        project_id,
        db=db,
    )
    return serialize_media(media)


@router.post("/projects/{project_id}/import-url/inspect", response_model=UrlInspectResponse)
def inspect_url_for_project(project_id: str, payload: UrlInspectRequest, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    try:
        return inspect_video_url(payload.url)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DownloadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/projects/{project_id}/import-url/confirm", response_model=MediaFileOut)
def confirm_url_download(project_id: str, payload: UrlDownloadConfirmRequest, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    settings = get_settings()
    app_cfg = get_app_config(db)
    max_mb = int(app_cfg.get("max_upload_mb") or settings.max_upload_mb)
    proj_dir = resolve_safe_path(settings.media_dir, project_id)
    proj_dir.mkdir(parents=True, exist_ok=True)

    try:
        downloaded = download_video_url(
            payload.url,
            dest_dir=proj_dir,
            format_id=payload.format_id,
            max_filesize_mb=max_mb,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DownloadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    project.source_type = "url"
    project.source_url = payload.url.strip()
    guessed_mime, _ = mimetypes.guess_type(downloaded.name)
    try:
        media = _register_probed_media(
            db, project, downloaded, downloaded.name, guessed_mime or "video/mp4"
        )
    except MediaProcessingError as exc:
        downloaded.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    add_processing_log(
        "IMPORT",
        f"Đã tải video từ URL: '{downloaded.name}' ({media.duration_seconds:.1f}s).",
        "INFO",
        project_id,
        db=db,
    )
    return serialize_media(media)


@router.post("/projects/{project_id}/probe-subtitles", response_model=MediaFileOut)
def probe_project_subtitles(
    project_id: str,
    scan_burned_in: bool = False,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    if not media:
        raise HTTPException(status_code=404, detail="Dự án chưa có file video.")

    video_path = Path(media.stored_path)
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file video gốc trên ổ đĩa.")

    app_cfg = get_app_config(db)
    try:
        probe = probe_media(
            video_path,
            verify_subtitle_content=True,
            detect_burned_in=True,
            force_ocr_probe=scan_burned_in,
            roi_bottom_ratio=float(app_cfg.get("ocr_roi_bottom_ratio") or 0.28),
        )
    except MediaProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    media.file_size_bytes = probe.file_size_bytes
    media.duration_seconds = probe.duration_seconds
    media.width = probe.width
    media.height = probe.height
    media.fps = probe.fps
    media.video_codec = probe.video_codec
    media.audio_tracks_json = json.dumps([t.__dict__ for t in probe.audio_tracks], ensure_ascii=False)
    media.subtitle_tracks_json = json.dumps([t.__dict__ for t in probe.subtitle_tracks], ensure_ascii=False)
    media.detected_case = probe.detected_case
    media.has_audio = probe.has_audio
    media.has_embedded_subtitles = probe.has_embedded_subtitles
    media.has_burned_in_subtitles = probe.has_burned_in_subtitles
    try:
        prev_ocr = json.loads(media.ocr_probe_json or "{}")
        if not isinstance(prev_ocr, dict):
            prev_ocr = {}
    except Exception:
        prev_ocr = {}
    prev_ocr["sample_texts"] = probe.burned_in_sample_texts
    prev_ocr["avg_confidence"] = probe.burned_in_avg_confidence
    prev_ocr["confidence_level"] = probe.burned_in_confidence_level
    prev_ocr["detected_roi_boxes"] = probe.burned_in_roi_boxes
    if prev_ocr.get("ocr_status") not in {"extracted", "extracting", "low_confidence"} or scan_burned_in:
        prev_ocr["ocr_status"] = "detected" if probe.has_burned_in_subtitles else "not_run"
    media.ocr_probe_json = json.dumps(prev_ocr, ensure_ascii=False)
    db.flush()

    add_processing_log(
        "PROBING",
        (
            f"Đã kiểm tra lại nguồn phụ đề ({probe.detected_case}): "
            f"{len([t for t in probe.subtitle_tracks if t.has_content])} track hợp lệ, "
            f"burned-in={'Có' if probe.has_burned_in_subtitles else 'Không'}."
        ),
        "INFO",
        project_id,
        db=db,
    )
    return serialize_media(media)


@router.post("/projects/{project_id}/ocr/extract")
def start_project_ocr_extraction(
    project_id: str,
    payload: OcrExtractRequest = OcrExtractRequest(),
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    if not media or not Path(media.stored_path).is_file():
        raise HTTPException(status_code=404, detail="Dự án chưa có file video hợp lệ để quét OCR.")
    db.commit()

    ocr_preview_manager.start_extraction(
        project_id,
        ocr_engine=payload.ocr_engine,
        ocr_mode=payload.ocr_mode,
        sample_fps=payload.sample_fps,
        sample_interval_seconds=payload.sample_interval_seconds,
        roi_bottom_ratio=payload.roi_bottom_ratio,
        roi_box=payload.roi_box.model_dump() if payload.roi_box else None,
        roi_boxes=[rb.model_dump() for rb in payload.roi_boxes] if payload.roi_boxes else None,
        auto_detect_region=payload.auto_detect_region,
        force_rescan=payload.force_rescan,
        sync=payload.sync,
    )
    return get_project_ocr_status(project_id, db=db)


@router.post("/projects/{project_id}/ocr/resume")
def resume_project_ocr_extraction(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    ocr_preview_manager.resume_extraction(project_id)
    return get_project_ocr_status(project_id, db=db)


@router.put("/projects/{project_id}/ocr/roi")
def save_project_ocr_roi(project_id: str, payload: OcrExtractRequest, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    from app.pipeline.worker import job_manager

    cur_media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    cur_status = "detected"
    if cur_media and cur_media.ocr_probe_json:
        try:
            cur_status = str(json.loads(cur_media.ocr_probe_json).get("ocr_status") or ("detected" if cur_media.has_burned_in_subtitles else "not_run"))
        except Exception:
            cur_status = "detected" if cur_media.has_burned_in_subtitles else "not_run"

    roi_boxes_list = [rb.model_dump() for rb in payload.roi_boxes] if payload.roi_boxes is not None else None
    clear_rois = payload.roi_box is None and (roi_boxes_list is not None and len(roi_boxes_list) == 0)
    job_manager._persist_media_ocr_state(
        project_id,
        ocr_status=cur_status,
        custom_roi_box=payload.roi_box.model_dump() if payload.roi_box else None,
        custom_roi_boxes=roi_boxes_list,
        clear_custom_rois=clear_rois,
        ocr_mode=payload.ocr_mode,
    )
    return get_project_ocr_status(project_id, db=db)


@router.post("/projects/{project_id}/ocr/pause")
def pause_project_ocr_extraction(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    ocr_preview_manager.pause_extraction(project_id)
    return get_project_ocr_status(project_id, db=db)


@router.post("/projects/{project_id}/ocr/cancel")
def cancel_project_ocr_extraction(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    ocr_preview_manager.cancel_extraction(project_id, reason="cancelled")
    return get_project_ocr_status(project_id, db=db)


@router.get("/projects/{project_id}/ocr/status")
def get_project_ocr_status(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    if not media:
        raise HTTPException(status_code=404, detail="Dự án chưa có file video.")
    db.refresh(media)

    ocr_track = db.scalar(
        select(SubtitleTrack)
        .where(
            SubtitleTrack.project_id == project_id,
            SubtitleTrack.source_kind.in_(["ocr", "ocr_plus_asr"]),
        )
        .order_by(SubtitleTrack.created_at.desc())
    )
    segs = (
        db.scalars(
            select(SubtitleSegment)
            .where(SubtitleSegment.track_id == ocr_track.id)
            .order_by(SubtitleSegment.segment_index)
        ).all()
        if ocr_track
        else []
    )
    return {
        "media": serialize_media(media, ocr_segment_count_override=len(segs) if ocr_track else None),
        "track_id": ocr_track.id if ocr_track else None,
        "segments": [serialize_segment(s) for s in segs],
    }


@router.post("/projects/{project_id}/import-subtitle")
def import_external_subtitle(
    project_id: str,
    file: UploadFile = File(...),
    mode: str = Form("auto"),
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    settings = get_settings()
    try:
        safe_name = validate_subtitle_upload(file.filename or "subtitle.srt")
        dest_path = resolve_safe_path(settings.subtitles_dir, f"{project_id}_{safe_name}")
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    content = file.file.read(20 * 1024 * 1024)
    dest_path.write_bytes(content)
    cues = parse_subtitle_file(dest_path)
    if not cues:
        raise HTTPException(status_code=400, detail="File phụ đề không chứa đoạn hội thoại hợp lệ.")

    existing = db.scalars(
        select(SubtitleTrack).where(SubtitleTrack.project_id == project_id).order_by(SubtitleTrack.created_at.desc())
    ).all()

    # Find best reference track for original_text + OCR bbox metadata (prefer active non-Vietnamese track, fallback to latest non-Vietnamese track)
    def _load_track_segs(track_id: str) -> List[SubtitleSegment]:
        return db.scalars(
            select(SubtitleSegment)
            .where(SubtitleSegment.track_id == track_id)
            .order_by(SubtitleSegment.segment_index)
        ).all()

    def _is_mostly_vietnamese(segs: List[SubtitleSegment]) -> bool:
        non_empty = [s for s in segs if (s.original_text or "").strip()]
        if not non_empty:
            return False
        vi_cnt = sum(1 for s in non_empty if has_vietnamese_diacritics(s.original_text))
        return vi_cnt >= max(1, int(len(non_empty) * 0.5))

    ref_segments: List[SubtitleSegment] = []
    ordered_candidates = sorted(existing, key=lambda t: (not t.is_active, t.source_kind == "imported"))
    for cand in ordered_candidates:
        segs = _load_track_segs(cand.id)
        if segs and not _is_mostly_vietnamese(segs):
            ref_segments = segs
            break

    def _match_ref_segment(idx0: int, cue_start: float, cue_end: float) -> SubtitleSegment | None:
        if not ref_segments:
            return None
        if len(ref_segments) == len(cues) and 0 <= idx0 < len(ref_segments):
            return ref_segments[idx0]
        best_seg: SubtitleSegment | None = None
        best_overlap = 0.0
        for rs in ref_segments:
            ov = min(cue_end, rs.end_seconds) - max(cue_start, rs.start_seconds)
            if ov > best_overlap:
                best_overlap = ov
                best_seg = rs
        if best_seg is not None and best_overlap >= 0.15:
            return best_seg
        cue_mid = 0.5 * (cue_start + cue_end)
        nearest = min(ref_segments, key=lambda rs: abs(0.5 * (rs.start_seconds + rs.end_seconds) - cue_mid))
        if abs(0.5 * (nearest.start_seconds + nearest.end_seconds) - cue_mid) <= 1.0:
            return nearest
        return None

    detected_mode = detect_imported_subtitle_kind(cues) if mode == "auto" else mode
    merge_vi_into_ref = detected_mode == "vietnamese" and bool(ref_segments)

    for t in existing:
        t.is_active = False

    track_name = (
        f"Bản dịch nhập ngoài ({safe_name})"
        if merge_vi_into_ref
        else (f"Song ngữ nhập ngoài ({safe_name})" if detected_mode == "bilingual" else f"Phụ đề nhập ngoài ({safe_name})")
    )
    track = SubtitleTrack(
        project_id=project_id,
        name=track_name,
        source_kind="imported",
        language=project.target_language if merge_vi_into_ref else project.source_language,
        is_active=True,
    )
    db.add(track)
    db.flush()

    for idx, c in enumerate(cues, start=1):
        ref_seg = _match_ref_segment(idx - 1, c.start_seconds, c.end_seconds)
        orig_text = c.original_text
        trans_text = c.translated_text or ""

        if detected_mode == "bilingual":
            split_pair = split_bilingual_cue_text(c.original_text)
            if split_pair is not None:
                orig_text, trans_text = split_pair
            elif ref_seg and (ref_seg.original_text or "").strip():
                orig_text = ref_seg.original_text
                trans_text = c.original_text
        elif merge_vi_into_ref:
            orig_text = ref_seg.original_text if ref_seg else ""
            trans_text = c.original_text
        elif detected_mode == "vietnamese" and mode == "translation":
            orig_text = ""
            trans_text = c.original_text

        db.add(
            SubtitleSegment(
                project_id=project_id,
                track_id=track.id,
                segment_index=idx,
                start_seconds=c.start_seconds,
                end_seconds=c.end_seconds,
                original_text=orig_text,
                translated_text=trans_text,
                speaker_id=c.speaker_id or (ref_seg.speaker_id if ref_seg else None),
                confidence=ref_seg.confidence if ref_seg else None,
                bbox_json=ref_seg.bbox_json if ref_seg else None,
                style_override_json=ref_seg.style_override_json if ref_seg else None,
                review_status="approved" if trans_text else "pending",
            )
        )
    db.flush()
    return {
        "track_id": track.id,
        "segment_count": len(cues),
        "detected_mode": "merged_translation" if merge_vi_into_ref else detected_mode,
    }


@router.api_route("/projects/{project_id}/video", methods=["GET", "HEAD"])
def stream_project_video(project_id: str, request: Request, db: Session = Depends(get_db)):
    if is_project_deleting(project_id):
        raise HTTPException(status_code=404, detail="Dự án đang được xóa.")
    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    if not media:
        raise HTTPException(status_code=404, detail="Dự án chưa có video.")
    file_path = Path(media.stored_path)
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file video trên ổ đĩa.")

    stat_res = file_path.stat()
    file_size = stat_res.st_size
    etag = f'W/"{file_size}-{stat_res.st_mtime_ns}"'
    last_modified = formatdate(stat_res.st_mtime, usegmt=True)
    cache_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=3600",
        "ETag": etag,
        "Last-Modified": last_modified,
    }
    inm = request.headers.get("if-none-match")
    if inm and (inm.strip() == etag or etag in [t.strip() for t in inm.split(",")]):
        return Response(status_code=304, headers=cache_headers)

    range_header = request.headers.get("range")
    content_type = media.mime_type or "video/mp4"
    is_head = request.method == "HEAD"

    if not range_header:
        full_headers = {**cache_headers, "Content-Length": str(file_size)}
        if is_head:
            return Response(status_code=200, media_type=content_type, headers=full_headers)

        def _iter_full():
            if not register_video_stream(project_id):
                return
            try:
                with file_path.open("rb") as f:
                    while not is_project_deleting(project_id):
                        chunk = f.read(512 * 1024)
                        if not chunk:
                            break
                        yield chunk
            finally:
                unregister_video_stream(project_id)

        return StreamingResponse(
            _iter_full(),
            media_type=content_type,
            headers=full_headers,
        )

    try:
        units, rng = range_header.split("=", 1)
        if units.strip().lower() != "bytes":
            raise ValueError()
        start_s, end_s = rng.split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
        end = min(end, file_size - 1)
        if start > end or start < 0:
            raise ValueError()
    except Exception:
        raise HTTPException(status_code=416, detail="Invalid Range header")

    chunk_len = end - start + 1
    headers = {
        **cache_headers,
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Content-Length": str(chunk_len),
    }
    if is_head:
        return Response(status_code=206, media_type=content_type, headers=headers)

    def _iter_range():
        if not register_video_stream(project_id):
            return
        try:
            with file_path.open("rb") as f:
                f.seek(start)
                remaining = chunk_len
                while remaining > 0 and not is_project_deleting(project_id):
                    data = f.read(min(256 * 1024, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data
        finally:
            unregister_video_stream(project_id)

    return StreamingResponse(_iter_range(), status_code=206, media_type=content_type, headers=headers)


@router.get("/projects/{project_id}/glossary", response_model=List[GlossaryItemOut])
def list_glossary(project_id: str, db: Session = Depends(get_db)):
    rows = db.scalars(
        select(TranslationGlossary).where(TranslationGlossary.project_id == project_id).order_by(TranslationGlossary.created_at)
    ).all()
    return [GlossaryItemOut.model_validate(r) for r in rows]


@router.post("/projects/{project_id}/glossary", response_model=GlossaryItemOut, status_code=status.HTTP_201_CREATED)
def add_glossary_item(project_id: str, payload: GlossaryItemCreate, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    row = TranslationGlossary(
        project_id=project_id,
        source_term=payload.source_term.strip(),
        target_term=payload.target_term.strip(),
        category=payload.category,
        notes=payload.notes,
    )
    db.add(row)
    db.flush()
    return GlossaryItemOut.model_validate(row)


@router.delete("/projects/{project_id}/glossary/{glossary_id}")
def delete_glossary_item(project_id: str, glossary_id: str, db: Session = Depends(get_db)):
    row = db.get(TranslationGlossary, glossary_id)
    if not row or row.project_id != project_id:
        raise HTTPException(status_code=404, detail="Không tìm thấy mục từ điển.")
    db.delete(row)
    return {"deleted": True}
