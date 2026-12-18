from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, load_only

from app.models import (
    SubtitleChangeHistory,
    SubtitleSegment,
    SubtitleSuggestion,
    SubtitleTrack,
    new_uuid,
)
from app.pipeline.smart_fix import SubtitleLimits, build_smart_length_proposal
from app.pipeline.validator import validate_segments
from app.services.settings_service import get_app_config


def _capture_track_snapshot(db: Session, track_id: str) -> Dict[str, Any]:
    segments = db.scalars(
        select(SubtitleSegment)
        .where(SubtitleSegment.track_id == track_id)
        .order_by(SubtitleSegment.segment_index, SubtitleSegment.start_seconds)
    ).all()
    suggestions = db.scalars(
        select(SubtitleSuggestion).where(SubtitleSuggestion.track_id == track_id)
    ).all()
    return {
        "segments": [
            {
                "id": s.id,
                "segment_index": s.segment_index,
                "start_seconds": s.start_seconds,
                "end_seconds": s.end_seconds,
                "original_text": s.original_text,
                "translated_text": s.translated_text,
                "speaker_id": s.speaker_id,
                "confidence": s.confidence,
                "review_status": s.review_status,
                "review_note": s.review_note,
                "validation_issues_json": s.validation_issues_json,
            }
            for s in segments
        ],
        "suggestions": [
            {
                "id": sg.id,
                "segment_id": sg.segment_id,
                "status": sg.status,
                "resolved_text": sg.resolved_text,
            }
            for sg in suggestions
        ],
    }


def _restore_track_snapshot(db: Session, project_id: str, track_id: str, snapshot: Dict[str, Any]) -> None:
    # Delete current segments cleanly, then re-insert snapshot segments preserving exact IDs & timestamps
    existing_segs = db.scalars(select(SubtitleSegment).where(SubtitleSegment.track_id == track_id)).all()
    existing_by_id = {s.id: s for s in existing_segs}
    snap_seg_ids = {item["id"] for item in snapshot.get("segments", [])}

    for seg_id, seg_obj in existing_by_id.items():
        if seg_id not in snap_seg_ids:
            db.delete(seg_obj)
    db.flush()

    for item in snapshot.get("segments", []):
        seg = existing_by_id.get(item["id"])
        if seg is None:
            seg = SubtitleSegment(
                id=item["id"],
                project_id=project_id,
                track_id=track_id,
                segment_index=item["segment_index"],
                start_seconds=item["start_seconds"],
                end_seconds=item["end_seconds"],
                original_text=item["original_text"],
                translated_text=item["translated_text"],
                speaker_id=item.get("speaker_id"),
                confidence=item.get("confidence"),
                review_status=item.get("review_status", "pending"),
                review_note=item.get("review_note"),
                validation_issues_json=item.get("validation_issues_json", "[]"),
            )
            db.add(seg)
        else:
            seg.segment_index = item["segment_index"]
            seg.start_seconds = item["start_seconds"]
            seg.end_seconds = item["end_seconds"]
            seg.original_text = item["original_text"]
            seg.translated_text = item["translated_text"]
            seg.speaker_id = item.get("speaker_id")
            seg.confidence = item.get("confidence")
            seg.review_status = item.get("review_status", "pending")
            seg.review_note = item.get("review_note")
            seg.validation_issues_json = item.get("validation_issues_json", "[]")
    db.flush()

    sug_map = {item["id"]: item for item in snapshot.get("suggestions", [])}
    suggestions = db.scalars(select(SubtitleSuggestion).where(SubtitleSuggestion.track_id == track_id)).all()
    for sg in suggestions:
        st = sug_map.get(sg.id)
        if st:
            sg.status = st["status"]
            sg.resolved_text = st.get("resolved_text")
    db.flush()


def _reindex_and_validate(db: Session, track_id: str) -> None:
    app_cfg = get_app_config(db)
    limits = SubtitleLimits.from_app_config(app_cfg)
    segs = db.scalars(
        select(SubtitleSegment)
        .where(SubtitleSegment.track_id == track_id)
        .order_by(SubtitleSegment.start_seconds, SubtitleSegment.segment_index)
    ).all()
    for idx, s in enumerate(segs, start=1):
        s.segment_index = idx
    issues_map = validate_segments(segs, limits=limits)
    for s in segs:
        s.validation_issues_json = json.dumps(issues_map.get(s.id, []), ensure_ascii=False)
    db.flush()


MAX_HISTORY_PER_TRACK = 20


def record_change_history(
    db: Session,
    *,
    project_id: str,
    track_id: str,
    action: str,
    summary: str,
    before_snapshot: Dict[str, Any],
    after_snapshot: Dict[str, Any],
    segment_id: Optional[str] = None,
    suggestion_id: Optional[str] = None,
) -> SubtitleChangeHistory:
    # Clear invalidated redo branches whenever a new edit occurs
    undone_rows = db.scalars(
        select(SubtitleChangeHistory).where(
            SubtitleChangeHistory.track_id == track_id,
            SubtitleChangeHistory.is_undone.is_(True),
        )
    ).all()
    for row in undone_rows:
        db.delete(row)

    entry = SubtitleChangeHistory(
        project_id=project_id,
        track_id=track_id,
        segment_id=segment_id,
        suggestion_id=suggestion_id,
        action=action,
        summary=summary,
        before_snapshot_json=json.dumps(before_snapshot, ensure_ascii=False),
        after_snapshot_json=json.dumps(after_snapshot, ensure_ascii=False),
        is_undone=False,
    )
    db.add(entry)
    db.flush()
    stale_rows = db.scalars(
        select(SubtitleChangeHistory)
        .options(load_only(SubtitleChangeHistory.id))
        .where(SubtitleChangeHistory.track_id == track_id)
        .order_by(SubtitleChangeHistory.created_at.desc())
        .offset(MAX_HISTORY_PER_TRACK)
    ).all()
    for stale in stale_rows:
        db.delete(stale)
    if stale_rows:
        db.flush()
    return entry


def _apply_suggestion_to_db(db: Session, sg: SubtitleSuggestion) -> bool:
    """Apply a single suggestion without committing or logging history yet. Returns True if applied."""
    seg = db.get(SubtitleSegment, sg.segment_id)
    if not seg:
        return False

    if sg.action_kind == "split_segment" and sg.proposed_splits_json:
        try:
            parts = json.loads(sg.proposed_splits_json)
        except Exception:
            parts = []
        if len(parts) < 2:
            return False

        # Keep first part in existing segment ID, insert remaining parts as new segments
        first = parts[0]
        seg.start_seconds = round(float(first["start_seconds"]), 3)
        seg.end_seconds = round(float(first["end_seconds"]), 3)
        if first.get("original_text"):
            seg.original_text = str(first["original_text"]).strip()
        seg.translated_text = str(first["translated_text"]).strip()
        seg.review_status = "accepted"

        base_idx = seg.segment_index
        for offset, part in enumerate(parts[1:], start=1):
            db.add(
                SubtitleSegment(
                    id=new_uuid(),
                    project_id=seg.project_id,
                    track_id=seg.track_id,
                    segment_index=base_idx + offset,
                    start_seconds=round(float(part["start_seconds"]), 3),
                    end_seconds=round(float(part["end_seconds"]), 3),
                    original_text=str(part.get("original_text") or "").strip(),
                    translated_text=str(part["translated_text"]).strip(),
                    speaker_id=seg.speaker_id,
                    confidence=seg.confidence,
                    review_status="accepted",
                )
            )
        sg.status = "accepted"
        sg.resolved_text = " / ".join(str(p["translated_text"]).strip() for p in parts)
        return True

    # Text replacement / line wrap / AI shorten
    if sg.suggested_translation is not None and sg.suggested_translation.strip() != "":
        seg.translated_text = sg.suggested_translation.strip()
        sg.resolved_text = seg.translated_text
    # NEVER alter timestamps unless an explicit timing proposal exists
    if sg.proposed_start_seconds is not None and sg.proposed_end_seconds is not None:
        if sg.proposed_end_seconds > sg.proposed_start_seconds:
            seg.start_seconds = round(sg.proposed_start_seconds, 3)
            seg.end_seconds = round(sg.proposed_end_seconds, 3)

    seg.review_status = "accepted"
    sg.status = "accepted"
    return True


def accept_suggestion(db: Session, suggestion_id: str) -> SubtitleSuggestion:
    sg = db.get(SubtitleSuggestion, suggestion_id)
    if not sg:
        raise ValueError("Không tìm thấy đề xuất.")
    before = _capture_track_snapshot(db, sg.track_id)
    _apply_suggestion_to_db(db, sg)
    _reindex_and_validate(db, sg.track_id)
    after = _capture_track_snapshot(db, sg.track_id)
    record_change_history(
        db,
        project_id=sg.project_id,
        track_id=sg.track_id,
        action="accept_suggestion",
        summary=f"Chấp nhận đề xuất ({sg.issue_type})",
        before_snapshot=before,
        after_snapshot=after,
        segment_id=sg.segment_id,
        suggestion_id=sg.id,
    )
    db.refresh(sg)
    return sg


def reject_suggestion(db: Session, suggestion_id: str) -> SubtitleSuggestion:
    sg = db.get(SubtitleSuggestion, suggestion_id)
    if not sg:
        raise ValueError("Không tìm thấy đề xuất.")
    before = _capture_track_snapshot(db, sg.track_id)
    sg.status = "rejected"
    seg = db.get(SubtitleSegment, sg.segment_id)
    if seg and seg.review_status in {"pending", "warning"}:
        seg.review_status = "ok"
    db.flush()
    after = _capture_track_snapshot(db, sg.track_id)
    record_change_history(
        db,
        project_id=sg.project_id,
        track_id=sg.track_id,
        action="reject_suggestion",
        summary=f"Từ chối đề xuất ({sg.issue_type}), giữ nguyên bản dịch hiện tại",
        before_snapshot=before,
        after_snapshot=after,
        segment_id=sg.segment_id,
        suggestion_id=sg.id,
    )
    db.refresh(sg)
    return sg


def manual_edit_suggestion(
    db: Session,
    suggestion_id: str,
    translated_text: str,
    original_text: Optional[str] = None,
) -> SubtitleSuggestion:
    sg = db.get(SubtitleSuggestion, suggestion_id)
    if not sg:
        raise ValueError("Không tìm thấy đề xuất.")
    seg = db.get(SubtitleSegment, sg.segment_id)
    if not seg:
        raise ValueError("Không tìm thấy đoạn phụ đề tương ứng.")

    before = _capture_track_snapshot(db, sg.track_id)
    seg.translated_text = translated_text.strip()
    if original_text is not None:
        seg.original_text = original_text.strip()
    seg.review_status = "edited"
    sg.status = "manually_edited"
    sg.resolved_text = seg.translated_text
    _reindex_and_validate(db, sg.track_id)
    after = _capture_track_snapshot(db, sg.track_id)

    record_change_history(
        db,
        project_id=sg.project_id,
        track_id=sg.track_id,
        action="manual_edit",
        summary=f"Tự chỉnh sửa câu #{seg.segment_index}",
        before_snapshot=before,
        after_snapshot=after,
        segment_id=sg.segment_id,
        suggestion_id=sg.id,
    )
    db.refresh(sg)
    return sg


def batch_process_suggestions(
    db: Session,
    project_id: str,
    track_id: str,
    action: str,
    suggestion_ids: Optional[List[str]] = None,
) -> int:
    stmt = select(SubtitleSuggestion).where(
        SubtitleSuggestion.project_id == project_id,
        SubtitleSuggestion.track_id == track_id,
        SubtitleSuggestion.status == "pending",
    )
    if action in {"accept_selected", "reject_selected"}:
        if not suggestion_ids:
            return 0
        stmt = stmt.where(SubtitleSuggestion.id.in_(suggestion_ids))

    targets = db.scalars(stmt.order_by(SubtitleSuggestion.created_at)).all()
    if not targets:
        return 0

    before = _capture_track_snapshot(db, track_id)
    count = 0
    if action in {"accept_all", "accept_selected"}:
        # Track segments already split in this batch so conflicting splits don't collide
        touched_segments: set[str] = set()
        for sg in targets:
            if sg.segment_id in touched_segments and sg.action_kind == "split_segment":
                continue
            if _apply_suggestion_to_db(db, sg):
                touched_segments.add(sg.segment_id)
                count += 1
        _reindex_and_validate(db, track_id)
        summary = f"Chấp nhận hàng loạt {count} đề xuất"
    elif action in {"reject_all", "reject_selected"}:
        for sg in targets:
            sg.status = "rejected"
            seg = db.get(SubtitleSegment, sg.segment_id)
            if seg and seg.review_status in {"pending", "warning"}:
                seg.review_status = "ok"
            count += 1
        db.flush()
        summary = f"Từ chối hàng loạt {count} đề xuất"
    else:
        raise ValueError(f"Thao tác hàng loạt không hợp lệ: {action}")

    after = _capture_track_snapshot(db, track_id)
    record_change_history(
        db,
        project_id=project_id,
        track_id=track_id,
        action=action,
        summary=summary,
        before_snapshot=before,
        after_snapshot=after,
    )
    return count


def undo_track_change(db: Session, project_id: str, track_id: str) -> Optional[SubtitleChangeHistory]:
    entry = db.scalar(
        select(SubtitleChangeHistory)
        .where(
            SubtitleChangeHistory.project_id == project_id,
            SubtitleChangeHistory.track_id == track_id,
            SubtitleChangeHistory.is_undone.is_(False),
        )
        .order_by(SubtitleChangeHistory.created_at.desc())
    )
    if not entry:
        return None
    before_snap = json.loads(entry.before_snapshot_json)
    _restore_track_snapshot(db, project_id, track_id, before_snap)
    _reindex_and_validate(db, track_id)
    entry.is_undone = True
    db.flush()
    return entry


def redo_track_change(db: Session, project_id: str, track_id: str) -> Optional[SubtitleChangeHistory]:
    entry = db.scalar(
        select(SubtitleChangeHistory)
        .where(
            SubtitleChangeHistory.project_id == project_id,
            SubtitleChangeHistory.track_id == track_id,
            SubtitleChangeHistory.is_undone.is_(True),
        )
        .order_by(SubtitleChangeHistory.created_at.asc())
    )
    if not entry:
        return None
    after_snap = json.loads(entry.after_snapshot_json)
    _restore_track_snapshot(db, project_id, track_id, after_snap)
    _reindex_and_validate(db, track_id)
    entry.is_undone = False
    db.flush()
    return entry


def scan_track_for_smart_length_suggestions(
    db: Session,
    project_id: str,
    track_id: str,
    *,
    ai_shorten_fn=None,
) -> List[SubtitleSuggestion]:
    app_cfg = get_app_config(db)
    limits = SubtitleLimits.from_app_config(app_cfg)
    segments = db.scalars(
        select(SubtitleSegment)
        .where(SubtitleSegment.track_id == track_id)
        .order_by(SubtitleSegment.segment_index)
    ).all()

    # Clear old pending smart_length suggestions for this track before re-scanning
    old_pending = db.scalars(
        select(SubtitleSuggestion).where(
            SubtitleSuggestion.track_id == track_id,
            SubtitleSuggestion.source_provider == "smart_length",
            SubtitleSuggestion.status == "pending",
        )
    ).all()
    for row in old_pending:
        db.delete(row)
    db.flush()

    created: List[SubtitleSuggestion] = []
    for seg in segments:
        proposal = build_smart_length_proposal(
            original_text=seg.original_text,
            translated_text=seg.translated_text,
            start_seconds=seg.start_seconds,
            end_seconds=seg.end_seconds,
            limits=limits,
            ai_shorten_fn=ai_shorten_fn,
        )
        if not proposal:
            continue
        sg = SubtitleSuggestion(
            project_id=project_id,
            track_id=track_id,
            segment_id=seg.id,
            source_provider="smart_length",
            issue_type=proposal.issue_type,
            severity=proposal.severity,
            reason=proposal.reason,
            original_text_snapshot=seg.original_text,
            current_translation_snapshot=seg.translated_text,
            suggested_translation=proposal.suggested_translation,
            action_kind=proposal.action_kind,
            proposed_splits_json=json.dumps(proposal.proposed_splits, ensure_ascii=False)
            if proposal.proposed_splits
            else None,
            status="pending",
        )
        db.add(sg)
        created.append(sg)

    db.flush()
    return created
