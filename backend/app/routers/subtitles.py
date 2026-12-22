from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import List, Optional
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.media.ffmpeg import MediaProcessingError, burn_in_subtitles
from app.media.subtitle_io import extract_tight_ocr_roi_fallback, format_ass, format_srt, format_vtt
from app.models import MediaFile, Project, SubtitleSegment, SubtitleTrack
from app.pipeline.smart_fix import SubtitleLimits, extend_segment_timings_for_cps
from app.pipeline.validator import validate_segments
from app.routers.serializers import serialize_segment, serialize_track
from app.schemas import (
    AssStyleConfig,
    ExportRequest,
    ExportResponse,
    SubtitleBulkRequest,
    SubtitleMergeRequest,
    SubtitleSegmentCreate,
    SubtitleSegmentOut,
    SubtitleSegmentUpdate,
    SubtitleSplitRequest,
    SubtitleTrackOut,
)
from app.security.validators import ValidationError, resolve_safe_path, sanitize_filename
from app.services.log_service import add_processing_log
from app.services.review_service import _capture_track_snapshot, record_change_history
from app.services.settings_service import get_app_config

router = APIRouter(prefix="/api", tags=["subtitles"])


def _reindex_and_validate_track(db: Session, track_id: str) -> List[SubtitleSegment]:
    limits = SubtitleLimits.from_app_config(get_app_config(db))
    segs = db.scalars(
        select(SubtitleSegment)
        .where(SubtitleSegment.track_id == track_id)
        .order_by(SubtitleSegment.start_seconds, SubtitleSegment.segment_index)
    ).all()
    for idx, seg in enumerate(segs, start=1):
        seg.segment_index = idx
    issues_map = validate_segments(segs, limits=limits)
    for seg in segs:
        issues = issues_map.get(seg.id, [])
        seg.validation_issues_json = json.dumps(issues, ensure_ascii=False)
    db.flush()
    return list(segs)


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
        raise HTTPException(status_code=404, detail="Dự án chưa có track phụ đề nào.")
    return track


@router.get("/projects/{project_id}/subtitles")
def get_project_subtitles(
    project_id: str,
    track_id: Optional[str] = None,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    tracks = db.scalars(
        select(SubtitleTrack).where(SubtitleTrack.project_id == project_id).order_by(SubtitleTrack.created_at.desc())
    ).all()
    if not tracks:
        try:
            proj_style = json.loads(getattr(project, "subtitle_style_json", "{}") or "{}")
        except Exception:
            proj_style = {}
        return {"tracks": [], "active_track": None, "segments": [], "style_config": proj_style}

    active = None
    if track_id:
        active = next((t for t in tracks if t.id == track_id), None)
    if not active:
        active = next((t for t in tracks if t.is_active), tracks[0])

    segments = db.scalars(
        select(SubtitleSegment)
        .where(SubtitleSegment.track_id == active.id)
        .order_by(SubtitleSegment.segment_index)
    ).all()

    active_out = serialize_track(active)
    try:
        proj_style = json.loads(getattr(project, "subtitle_style_json", "{}") or "{}")
        if not isinstance(proj_style, dict):
            proj_style = {}
    except Exception:
        proj_style = {}
    merged_style = {**proj_style, **(active_out.style_config or {})}

    return {
        "tracks": [serialize_track(t) for t in tracks],
        "active_track": active_out,
        "segments": [serialize_segment(s) for s in segments],
        "style_config": merged_style,
    }


@router.get("/projects/{project_id}/style")
def get_project_subtitle_style(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    active = db.scalar(
        select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
    )
    if not active:
        active = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id))

    try:
        proj_style = json.loads(getattr(project, "subtitle_style_json", "{}") or "{}")
        if not isinstance(proj_style, dict):
            proj_style = {}
    except Exception:
        proj_style = {}
    if active and active.style_config_json:
        try:
            tr_style = json.loads(active.style_config_json or "{}")
            if isinstance(tr_style, dict) and tr_style:
                proj_style = {**proj_style, **tr_style}
        except Exception:
            pass
    return {"project_id": project_id, "style_config": proj_style}


@router.put("/projects/{project_id}/style")
def update_project_subtitle_style(
    project_id: str,
    payload: AssStyleConfig,
    db: Session = Depends(get_db),
):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    data_json = json.dumps(payload.model_dump(), ensure_ascii=False)
    project.subtitle_style_json = data_json
    active = db.scalar(
        select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
    )
    if not active:
        active = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id))
    if active:
        active.style_config_json = data_json
    db.flush()
    return {"project_id": project_id, "style_config": payload.model_dump()}


@router.post("/projects/{project_id}/subtitles", response_model=SubtitleSegmentOut, status_code=status.HTTP_201_CREATED)
def add_subtitle_segment(project_id: str, payload: SubtitleSegmentCreate, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    track = db.scalar(
        select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True))
    )
    if not track:
        track = SubtitleTrack(
            project_id=project_id,
            name="Phụ đề thủ công",
            source_kind="manual",
            language=project.source_language,
            is_active=True,
        )
        db.add(track)
        db.flush()

    seg = SubtitleSegment(
        project_id=project_id,
        track_id=track.id,
        segment_index=999999,
        start_seconds=round(payload.start_seconds, 3),
        end_seconds=round(payload.end_seconds, 3),
        original_text=payload.original_text.strip(),
        translated_text=payload.translated_text.strip(),
        speaker_id=payload.speaker_id,
        review_status="edited",
    )
    db.add(seg)
    db.flush()
    _reindex_and_validate_track(db, track.id)
    db.refresh(seg)
    return serialize_segment(seg)


@router.put("/subtitles/{subtitle_id}", response_model=SubtitleSegmentOut)
def update_subtitle_segment(subtitle_id: str, payload: SubtitleSegmentUpdate, db: Session = Depends(get_db)):
    seg = db.get(SubtitleSegment, subtitle_id)
    if not seg:
        raise HTTPException(status_code=404, detail="Không tìm thấy đoạn phụ đề.")

    new_start = payload.start_seconds if payload.start_seconds is not None else seg.start_seconds
    new_end = payload.end_seconds if payload.end_seconds is not None else seg.end_seconds
    if new_end <= new_start:
        raise HTTPException(status_code=400, detail="Thời gian kết thúc phải lớn hơn thời gian bắt đầu.")

    before = _capture_track_snapshot(db, seg.track_id)
    seg.start_seconds = round(new_start, 3)
    seg.end_seconds = round(new_end, 3)
    if payload.original_text is not None:
        seg.original_text = payload.original_text
    if payload.translated_text is not None:
        seg.translated_text = payload.translated_text
    if payload.speaker_id is not None:
        seg.speaker_id = payload.speaker_id or None
    if payload.review_note is not None:
        seg.review_note = payload.review_note
    if payload.region_id is not None:
        seg.region_id = payload.region_id or "default"
    if "bbox" in payload.model_fields_set:
        seg.bbox_json = json.dumps(payload.bbox, ensure_ascii=False) if payload.bbox else None
    if "style_override" in payload.model_fields_set:
        seg.style_override_json = json.dumps(payload.style_override, ensure_ascii=False) if payload.style_override else None
    seg.review_status = payload.review_status or "edited"

    _reindex_and_validate_track(db, seg.track_id)
    after = _capture_track_snapshot(db, seg.track_id)
    record_change_history(
        db,
        project_id=seg.project_id,
        track_id=seg.track_id,
        action="manual_edit",
        summary=f"Chỉnh sửa câu #{seg.segment_index}",
        before_snapshot=before,
        after_snapshot=after,
        segment_id=seg.id,
    )
    db.refresh(seg)
    return serialize_segment(seg)


@router.delete("/subtitles/{subtitle_id}")
def delete_subtitle_segment(subtitle_id: str, db: Session = Depends(get_db)):
    seg = db.get(SubtitleSegment, subtitle_id)
    if not seg:
        raise HTTPException(status_code=404, detail="Không tìm thấy đoạn phụ đề.")
    project_id = seg.project_id
    track_id = seg.track_id
    seg_idx = seg.segment_index
    before = _capture_track_snapshot(db, track_id)
    db.delete(seg)
    db.flush()
    _reindex_and_validate_track(db, track_id)
    after = _capture_track_snapshot(db, track_id)
    record_change_history(
        db,
        project_id=project_id,
        track_id=track_id,
        action="manual_edit",
        summary=f"Xóa câu #{seg_idx}",
        before_snapshot=before,
        after_snapshot=after,
    )
    return {"deleted": True, "id": subtitle_id}


def _split_text_half(text: str, explicit_idx: Optional[int]) -> tuple[str, str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return "", ""
    if explicit_idx is not None and 0 < explicit_idx < len(cleaned):
        return cleaned[:explicit_idx].strip(), cleaned[explicit_idx:].strip()
    words = cleaned.split()
    if len(words) <= 1:
        mid = max(1, len(cleaned) // 2)
        return cleaned[:mid], cleaned[mid:]
    mid_w = len(words) // 2
    return " ".join(words[:mid_w]), " ".join(words[mid_w:])


@router.post("/subtitles/{subtitle_id}/split")
def split_subtitle_segment(subtitle_id: str, payload: SubtitleSplitRequest, db: Session = Depends(get_db)):
    seg = db.get(SubtitleSegment, subtitle_id)
    if not seg:
        raise HTTPException(status_code=404, detail="Không tìm thấy đoạn phụ đề.")

    dur = seg.end_seconds - seg.start_seconds
    if dur < 0.2:
        raise HTTPException(status_code=400, detail="Đoạn phụ đề quá ngắn để tách.")

    before = _capture_track_snapshot(db, seg.track_id)
    split_t = payload.split_time_seconds
    if split_t is None or not (seg.start_seconds + 0.08 < split_t < seg.end_seconds - 0.08):
        split_t = round((seg.start_seconds + seg.end_seconds) / 2.0, 3)

    orig_a, orig_b = _split_text_half(seg.original_text, payload.original_split_index)
    trans_a, trans_b = _split_text_half(seg.translated_text, payload.translated_split_index)

    old_end = seg.end_seconds
    seg.end_seconds = round(split_t, 3)
    seg.original_text = orig_a
    seg.translated_text = trans_a
    seg.review_status = "edited"

    second = SubtitleSegment(
        project_id=seg.project_id,
        track_id=seg.track_id,
        segment_index=seg.segment_index + 1,
        start_seconds=round(split_t, 3),
        end_seconds=old_end,
        original_text=orig_b,
        translated_text=trans_b,
        speaker_id=seg.speaker_id,
        confidence=seg.confidence,
        review_status="edited",
        region_id=seg.region_id,
        bbox_json=seg.bbox_json,
        style_override_json=seg.style_override_json,
    )
    db.add(second)
    db.flush()
    segs = _reindex_and_validate_track(db, seg.track_id)
    after = _capture_track_snapshot(db, seg.track_id)
    record_change_history(
        db,
        project_id=seg.project_id,
        track_id=seg.track_id,
        action="smart_split",
        summary=f"Tách câu #{seg.segment_index}",
        before_snapshot=before,
        after_snapshot=after,
        segment_id=seg.id,
    )
    return {"segments": [serialize_segment(s) for s in segs]}


@router.post("/subtitles/{subtitle_id}/merge")
def merge_subtitle_segments(subtitle_id: str, payload: SubtitleMergeRequest, db: Session = Depends(get_db)):
    first = db.get(SubtitleSegment, subtitle_id)
    second = db.get(SubtitleSegment, payload.next_segment_id)
    if not first or not second or first.track_id != second.track_id:
        raise HTTPException(status_code=404, detail="Không tìm thấy cặp phụ đề hợp lệ để gộp.")
    if first.id == second.id:
        raise HTTPException(status_code=400, detail="Không thể gộp cùng một đoạn.")

    before = _capture_track_snapshot(db, first.track_id)
    ordered = sorted([first, second], key=lambda s: (s.start_seconds, s.segment_index))
    keep, drop = ordered[0], ordered[1]

    keep.start_seconds = min(keep.start_seconds, drop.start_seconds)
    keep.end_seconds = max(keep.end_seconds, drop.end_seconds)
    keep.original_text = " ".join(x for x in [keep.original_text.strip(), drop.original_text.strip()] if x).strip()
    keep.translated_text = " ".join(x for x in [keep.translated_text.strip(), drop.translated_text.strip()] if x).strip()
    keep.review_status = "edited"
    try:
        kb = json.loads(keep.bbox_json) if keep.bbox_json else None
    except Exception:
        kb = None
    try:
        db_box = json.loads(drop.bbox_json) if drop.bbox_json else None
    except Exception:
        db_box = None
    if isinstance(kb, dict) and isinstance(db_box, dict):
        ux1 = min(float(kb.get("x", 0)), float(db_box.get("x", 0)))
        uy1 = min(float(kb.get("y", 0)), float(db_box.get("y", 0)))
        ux2 = max(float(kb.get("x", 0)) + float(kb.get("w", 0)), float(db_box.get("x", 0)) + float(db_box.get("w", 0)))
        uy2 = max(float(kb.get("y", 0)) + float(kb.get("h", 0)), float(db_box.get("y", 0)) + float(db_box.get("h", 0)))
        keep.bbox_json = json.dumps(
            {
                "x": round(ux1, 4),
                "y": round(uy1, 4),
                "w": round(max(0.02, ux2 - ux1), 4),
                "h": round(max(0.02, uy2 - uy1), 4),
            },
            ensure_ascii=False,
        )
    elif isinstance(db_box, dict) and not isinstance(kb, dict):
        keep.bbox_json = drop.bbox_json

    db.delete(drop)
    db.flush()
    segs = _reindex_and_validate_track(db, keep.track_id)
    after = _capture_track_snapshot(db, keep.track_id)
    record_change_history(
        db,
        project_id=keep.project_id,
        track_id=keep.track_id,
        action="manual_edit",
        summary=f"Gộp câu #{keep.segment_index}",
        before_snapshot=before,
        after_snapshot=after,
        segment_id=keep.id,
    )
    return {"segments": [serialize_segment(s) for s in segs]}


@router.post("/projects/{project_id}/subtitles/bulk")
def bulk_update_subtitles(project_id: str, payload: SubtitleBulkRequest, db: Session = Depends(get_db)):
    track = _get_active_track(db, project_id)
    before = _capture_track_snapshot(db, track.id)
    segs = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == track.id).order_by(SubtitleSegment.segment_index)
    ).all()
    by_id = {s.id: s for s in segs}

    if payload.action == "update_many":
        for item in payload.items:
            seg = by_id.get(item.id)
            if not seg:
                continue
            if item.start_seconds is not None and item.end_seconds is not None and item.end_seconds > item.start_seconds:
                seg.start_seconds = round(item.start_seconds, 3)
                seg.end_seconds = round(item.end_seconds, 3)
            if item.original_text is not None:
                seg.original_text = item.original_text
            if item.translated_text is not None:
                seg.translated_text = item.translated_text
            if item.speaker_id is not None:
                seg.speaker_id = item.speaker_id or None
            seg.review_status = item.review_status or "edited"

    elif payload.action == "search_replace":
        query = payload.search_text or ""
        repl = payload.replace_text or ""
        if not query:
            raise HTTPException(status_code=400, detail="Thiếu từ khóa cần tìm kiếm.")
        flags = 0 if payload.case_sensitive else re.IGNORECASE
        pattern = re.compile(re.escape(query), flags)
        target_ids = set(payload.segment_ids) if payload.segment_ids else set(by_id.keys())
        for seg_id in target_ids:
            seg = by_id.get(seg_id)
            if not seg:
                continue
            if payload.field_target in {"original_text", "both"}:
                seg.original_text = pattern.sub(repl, seg.original_text)
            if payload.field_target in {"translated_text", "both"}:
                seg.translated_text = pattern.sub(repl, seg.translated_text)
            seg.review_status = "edited"

    elif payload.action == "shift_time":
        delta = float(payload.shift_seconds or 0.0)
        target_ids = set(payload.segment_ids) if payload.segment_ids else set(by_id.keys())
        for seg_id in target_ids:
            seg = by_id.get(seg_id)
            if not seg:
                continue
            dur = max(0.1, seg.end_seconds - seg.start_seconds)
            new_start = max(0.0, round(seg.start_seconds + delta, 3))
            seg.start_seconds = new_start
            seg.end_seconds = round(new_start + dur, 3)
            seg.review_status = "edited"

    elif payload.action == "clear_translations":
        target_ids = set(payload.segment_ids) if payload.segment_ids else set(by_id.keys())
        for seg_id in target_ids:
            seg = by_id.get(seg_id)
            if not seg:
                continue
            seg.translated_text = ""
            seg.review_status = "pending"

    elif payload.action == "delete_all":
        for seg in segs:
            db.delete(seg)
        db.flush()

    updated = _reindex_and_validate_track(db, track.id)
    after = _capture_track_snapshot(db, track.id)
    summary_map = {
        "clear_translations": "Xóa toàn bộ phụ đề Tiếng Việt",
        "delete_all": "Xóa tất cả các câu phụ đề",
    }
    record_change_history(
        db,
        project_id=project_id,
        track_id=track.id,
        action="manual_edit",
        summary=summary_map.get(payload.action, f"Chỉnh sửa hàng loạt ({payload.action})"),
        before_snapshot=before,
        after_snapshot=after,
    )
    return {"segments": [serialize_segment(s) for s in updated]}


@router.post("/projects/{project_id}/subtitles/extend-cps-timing")
def extend_subtitles_cps_timing(project_id: str, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")
    track = _get_active_track(db, project_id)
    segs = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == track.id).order_by(SubtitleSegment.segment_index)
    ).all()
    if not segs:
        return {"updated_count": 0, "segments": []}

    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    media_dur = float(media.duration_seconds) if (media and media.duration_seconds) else None
    limits = SubtitleLimits.from_app_config(get_app_config(db))
    before = _capture_track_snapshot(db, track.id)
    updated_count = extend_segment_timings_for_cps(
        list(segs),
        limits,
        media_duration_seconds=media_dur,
    )
    if updated_count > 0:
        db.flush()
        after = _capture_track_snapshot(db, track.id)
        record_change_history(
            db,
            project_id=project_id,
            track_id=track.id,
            action="manual_edit",
            summary=f"Tự động nới thời lượng kết thúc cho {updated_count} câu để giảm CPS",
            before_snapshot=before,
            after_snapshot=after,
        )
    return {
        "updated_count": updated_count,
        "segments": [serialize_segment(s) for s in segs],
    }


@router.post("/projects/{project_id}/subtitles/tracks/{track_id}/activate")
def activate_track(project_id: str, track_id: str, db: Session = Depends(get_db)):
    tracks = db.scalars(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id)).all()
    found = False
    for t in tracks:
        t.is_active = t.id == track_id
        if t.id == track_id:
            found = True
    if not found:
        raise HTTPException(status_code=404, detail="Không tìm thấy subtitle track.")
    return {"active_track_id": track_id}


@router.post("/projects/{project_id}/export", response_model=ExportResponse)
async def export_project_subtitles(project_id: str, payload: ExportRequest, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    track = _get_active_track(db, project_id, payload.track_id)
    segments = db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.track_id == track.id).order_by(SubtitleSegment.segment_index)
    ).all()
    if not segments:
        raise HTTPException(status_code=400, detail="Không có đoạn phụ đề nào để xuất.")

    settings = get_settings()
    settings.ensure_storage_dirs()
    base_name = sanitize_filename(project.name, fallback="vietdub_subtitles")
    stem = Path(base_name).stem or "vietdub_subtitles"
    suffix_mode = payload.content_mode

    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    play_w = media.width if media and media.width else 1920
    play_h = media.height if media and media.height else 1080
    app_cfg = get_app_config(db)
    base_ass_style = dict(app_cfg.get("ass_style") or {})
    if "ass_style" in payload.model_fields_set and payload.ass_style is not None:
        ass_style = {**payload.ass_style.model_dump(), **base_ass_style, **payload.ass_style.model_dump(exclude_unset=True)}
    else:
        ass_style = {**payload.ass_style.model_dump(), **base_ass_style}

    def _unique_export_path(ext: str) -> tuple[str, Path]:
        base_fn = f"{stem}_{suffix_mode}.{ext}"
        cand = resolve_safe_path(settings.exports_dir, base_fn)
        if cand.exists() and not payload.confirm_overwrite:
            idx = 1
            while True:
                alt_fn = f"{stem}_{suffix_mode}_{idx}.{ext}"
                alt = resolve_safe_path(settings.exports_dir, alt_fn)
                if not alt.exists():
                    return alt_fn, alt
                idx += 1
        return base_fn, cand

    if payload.format == "srt":
        text = format_srt(segments, content_mode=suffix_mode, bilingual_order=payload.bilingual_order)
        filename, out_path = _unique_export_path("srt")
        out_path.write_text(text, encoding="utf-8")

    elif payload.format == "vtt":
        text = format_vtt(segments, content_mode=suffix_mode, bilingual_order=payload.bilingual_order)
        filename, out_path = _unique_export_path("vtt")
        out_path.write_text(text, encoding="utf-8")

    elif payload.format == "ass":
        text = format_ass(
            segments,
            content_mode=suffix_mode,
            style_config=ass_style,
            play_res_x=play_w,
            play_res_y=play_h,
            bilingual_order=payload.bilingual_order,
            fallback_ocr_bbox=extract_tight_ocr_roi_fallback(media),
        )
        filename, out_path = _unique_export_path("ass")
        out_path.write_text(text, encoding="utf-8")

    elif payload.format == "mp4":
        if not media or not Path(media.stored_path).is_file():
            raise HTTPException(status_code=400, detail="Cần có video gốc để xuất MP4 burn-in.")

        ass_content = format_ass(
            segments,
            content_mode=suffix_mode,
            style_config=ass_style,
            play_res_x=play_w,
            play_res_y=play_h,
            bilingual_order=payload.bilingual_order,
            fallback_ocr_bbox=extract_tight_ocr_roi_fallback(media),
        )
        temp_ass = resolve_safe_path(settings.exports_dir, f"{stem}_{suffix_mode}_burnin.ass")
        temp_ass.write_text(ass_content, encoding="utf-8")

        filename = f"{stem}_{suffix_mode}_subtitled.mp4"
        out_path = resolve_safe_path(settings.exports_dir, filename)
        add_processing_log("EXPORTING", f"Bắt đầu burn-in phụ đề vào MP4 ({payload.mp4_resolution})...", "INFO", project_id, db=db)
        try:
            await asyncio.to_thread(
                burn_in_subtitles,
                Path(media.stored_path),
                temp_ass,
                out_path,
                payload.mp4_resolution,
                payload.mp4_crf,
                payload.mp4_preset,
                media.duration_seconds,
            )
        except MediaProcessingError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            temp_ass.unlink(missing_ok=True)
        add_processing_log("EXPORTING", f"Hoàn tất xuất video MP4 burn-in: {filename}", "INFO", project_id, db=db)
    else:
        raise HTTPException(status_code=400, detail="Định dạng xuất không được hỗ trợ.")

    return ExportResponse(
        export_id=filename,
        filename=filename,
        format=payload.format,
        content_mode=suffix_mode,
        file_size_bytes=out_path.stat().st_size,
        download_url=f"/api/exports/{quote(filename, safe='')}",
    )


@router.get("/exports/{filename}")
def download_export(filename: str):
    settings = get_settings()
    try:
        safe_name = sanitize_filename(filename)
        file_path = resolve_safe_path(settings.exports_dir, safe_name)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy file đã xuất.")
    return FileResponse(path=str(file_path), filename=safe_name)
