"""Audio-only Speaker Management, UUID-keyed Correction Memory, Voice Priority & Review Queue service."""
from __future__ import annotations

import json
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.models import (
    DubbingProject,
    DubbingSegment,
    DubbingSegmentState,
    DubbingSpeaker,
    MediaFile,
    SpeakerCorrection,
    SpeakerEmbedding,
    SpeakerJob,
    SpeakerSegment,
    SubtitleSegment,
    TTSVoice,
)
from app.security.validators import ValidationError
from app.services.dubbing_service import ensure_dubbing_project, sync_subtitles_to_dubbing
from app.services.speaker_engine import (
    check_speaker_models,
    deserialize_embedding,
    map_turns_to_subtitles,
)

# Dedicated voice reserved exclusively for SPEAKER_00 (Người kể chuyện).
# Keeps 'Hải Đăng' and 'Trúc Ly' completely free for regular character speakers.
NARRATOR_VOICE_ID = "Thiện Minh"

# Curated preset voices actually available in VieNeu-TTS (excluding NARRATOR_VOICE_ID).
FALLBACK_VOICE_POOL = {
    "male_like": ["Hải Đăng", "Thái Sơn", "Minh Triết", "Quang Sơn", "Minh Đức"],
    "female_like": ["Trúc Ly", "Mai Anh", "Thục Đoan", "Thùy Dung", "Ngọc Trân"],
    "uncertain": ["Hải Đăng", "Trúc Ly", "Mai Anh", "Quang Sơn"],
}


def resolve_effective_voice(
    seg: DubbingSegment,
    speaker: Optional[DubbingSpeaker],
    dp: DubbingProject,
) -> Tuple[str, str]:
    """Exact Voice Priority:
    1. Explicit per-sentence voice_override_id
    2. Speaker default voice_id (when speaker assigned & multi_speaker or custom)
    3. Project default_voice_id
    4. Fallback 'Hải Đăng'
    Returns (voice_id, source_tag).
    """
    if (seg.voice_override_id or "").strip():
        return seg.voice_override_id.strip(), "segment_override"
    if speaker is not None and (speaker.voice_id or "").strip():
        if (dp.mode or "single_voice") == "multi_speaker" or speaker.speaker_key != "default_speaker":
            return speaker.voice_id.strip(), "speaker_default"
    if (dp.default_voice_id or "").strip():
        return dp.default_voice_id.strip(), "project_default"
    return "Hải Đăng", "fallback"


def resolve_project_audio_source(db: Session, project_id: str) -> Optional[Path]:
    """Prefer clean separated vocal stem if available; else original project video/audio."""
    dp = db.scalar(select(DubbingProject).where(DubbingProject.project_id == project_id))
    if dp and dp.separated_vocals_path and Path(dp.separated_vocals_path).is_file():
        return Path(dp.separated_vocals_path)
    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    if media and media.extracted_audio_path and Path(media.extracted_audio_path).is_file():
        return Path(media.extracted_audio_path)
    if media and media.has_audio and media.stored_path and Path(media.stored_path).is_file():
        return Path(media.stored_path)
    return None


def _load_existing_anchor_embeddings(db: Session, dp_id: str) -> Dict[str, List[np.ndarray]]:
    rows = db.scalars(
        select(SpeakerEmbedding).where(SpeakerEmbedding.dubbing_project_id == dp_id)
    ).all()
    active_uuids = {
        sp.speaker_uuid
        for sp in db.scalars(
            select(DubbingSpeaker).where(
                DubbingSpeaker.dubbing_project_id == dp_id,
                DubbingSpeaker.status != "merged",
            )
        ).all()
    }
    by_uuid: Dict[str, List[np.ndarray]] = defaultdict(list)
    for row in rows:
        if row.speaker_uuid not in active_uuids:
            continue
        if row.is_anchor or len(by_uuid[row.speaker_uuid]) < 4:
            by_uuid[row.speaker_uuid].append(deserialize_embedding(row.embedding_blob))
    return dict(by_uuid)


def clear_project_speakers_for_fresh_analysis(db: Session, dp: DubbingProject) -> None:
    """Wipe all previous speaker diarization data & manual edits for a clean re-analysis.

    Deletes embeddings, turns, correction history, and all non-default DubbingSpeaker rows,
    and clears per-segment speaker/override assignments. Single-voice mode data is untouched.
    """
    db.execute(delete(SpeakerEmbedding).where(SpeakerEmbedding.dubbing_project_id == dp.id))
    db.execute(delete(SpeakerSegment).where(SpeakerSegment.dubbing_project_id == dp.id))
    db.execute(delete(SpeakerCorrection).where(SpeakerCorrection.dubbing_project_id == dp.id))
    db.execute(
        delete(DubbingSpeaker).where(
            DubbingSpeaker.dubbing_project_id == dp.id,
            DubbingSpeaker.speaker_key != "default_speaker",
        )
    )
    for seg in db.scalars(
        select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)
    ).all():
        seg.speaker_uuid = None
        seg.speaker_id = None
        seg.voice_override_id = None
        seg.diarization_confidence = None
        seg.diarization_status = "unassigned"
    for sub in db.scalars(
        select(SubtitleSegment).where(SubtitleSegment.project_id == dp.project_id)
    ).all():
        sub.speaker_id = None
    db.flush()


def _prune_empty_speakers(db: Session, dp_id: str) -> int:
    """Automatically delete non-protected speakers that have 0 mapped subtitle/dubbing segments."""
    used_uuids = {
        su
        for (su,) in db.execute(
            select(DubbingSegment.speaker_uuid).where(
                DubbingSegment.dubbing_project_id == dp_id,
                DubbingSegment.speaker_uuid.is_not(None),
            )
        ).all()
    }
    candidates = list(
        db.scalars(
            select(DubbingSpeaker).where(
                DubbingSpeaker.dubbing_project_id == dp_id,
                DubbingSpeaker.status != "merged",
            )
        ).all()
    )
    removed = 0
    for sp in candidates:
        if sp.speaker_key in {"default_speaker", "SPEAKER_00"}:
            continue
        if sp.speaker_uuid in used_uuids:
            continue
        db.execute(
            delete(SpeakerEmbedding).where(
                SpeakerEmbedding.dubbing_project_id == dp_id,
                SpeakerEmbedding.speaker_uuid == sp.speaker_uuid,
            )
        )
        for tr in db.scalars(
            select(SpeakerSegment).where(
                SpeakerSegment.dubbing_project_id == dp_id,
                SpeakerSegment.speaker_uuid == sp.speaker_uuid,
            )
        ).all():
            tr.speaker_uuid = None
            tr.speaker_id = None
        db.delete(sp)
        removed += 1
    if removed:
        db.flush()
        # Compact numbering so active speakers never leave gaps (SPEAKER_01..N)
        rem_spks = list(
            db.scalars(
                select(DubbingSpeaker)
                .where(
                    DubbingSpeaker.dubbing_project_id == dp_id,
                    DubbingSpeaker.status != "merged",
                    DubbingSpeaker.speaker_key != "default_speaker",
                )
                .order_by(DubbingSpeaker.speaker_key)
            ).all()
        )
        key_remap: Dict[str, str] = {}
        next_idx = 1
        for sp in rem_spks:
            if sp.speaker_key == "SPEAKER_00":
                continue
            new_key = f"SPEAKER_{next_idx:02d}"
            if sp.speaker_key != new_key:
                key_remap[sp.speaker_key] = new_key
                sp.speaker_key = new_key
                if sp.display_name.startswith("Người nói "):
                    sp.display_name = f"Người nói {next_idx:02d}"
            next_idx += 1
        if key_remap:
            dp_row = db.get(DubbingProject, dp_id)
            for seg in db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp_id)).all():
                if seg.speaker_id in key_remap:
                    seg.speaker_id = key_remap[seg.speaker_id]
            for tr in db.scalars(select(SpeakerSegment).where(SpeakerSegment.dubbing_project_id == dp_id)).all():
                if tr.speaker_id in key_remap:
                    tr.speaker_id = key_remap[tr.speaker_id]
            if dp_row is not None:
                for sub in db.scalars(select(SubtitleSegment).where(SubtitleSegment.project_id == dp_row.project_id)).all():
                    if sub.speaker_id in key_remap:
                        sub.speaker_id = key_remap[sub.speaker_id]
            db.flush()
    return removed


def persist_diarization_result(
    db: Session,
    dp: DubbingProject,
    diar_result: Dict[str, Any],
    *,
    auto_assign_voices: bool = True,
) -> Dict[str, Any]:
    """Persist diarization output while preserving immutable UUIDs, voices, and manual overrides."""
    existing_speakers = {
        sp.speaker_uuid: sp
        for sp in db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id)).all()
    }
    used_voices = {
        sp.voice_id
        for sp in existing_speakers.values()
        if sp.status != "merged" and sp.speaker_key != "default_speaker"
    }

    db.execute(delete(SpeakerEmbedding).where(SpeakerEmbedding.dubbing_project_id == dp.id))
    db.execute(delete(SpeakerSegment).where(SpeakerSegment.dubbing_project_id == dp.id))

    # Always reserve SPEAKER_00 as protected narrator/fallback speaker locked to NARRATOR_VOICE_ID.
    active_by_uuid: Dict[str, DubbingSpeaker] = {}
    narrator_spk: Optional[DubbingSpeaker] = next(
        (sp for sp in existing_speakers.values() if sp.speaker_key == "SPEAKER_00" and sp.status != "merged"),
        None,
    )
    if narrator_spk is None:
        narrator_spk = DubbingSpeaker(
            dubbing_project_id=dp.id,
            speaker_uuid=str(uuid.uuid4()),
            speaker_key="SPEAKER_00",
            display_name="Người kể chuyện",
            provider_id=dp.provider or "vieneu",
            model_id=dp.model_id or "v3-turbo-int8",
            voice_id=NARRATOR_VOICE_ID,
            default_style=dp.default_style or "neutral",
            speech_rate=dp.default_speech_rate or 1.0,
            volume=1.0,
            status="auto_accepted",
            confidence=1.0,
            turn_count=0,
            total_speech_seconds=0.0,
            is_auto_detected=True,
            voice_locked=True,
        )
        db.add(narrator_spk)
        db.flush()
    else:
        narrator_spk.display_name = narrator_spk.display_name or "Người kể chuyện"
        narrator_spk.voice_id = NARRATOR_VOICE_ID
        narrator_spk.is_auto_detected = True
        narrator_spk.voice_locked = True
    active_by_uuid[narrator_spk.speaker_uuid] = narrator_spk
    used_voices.add(NARRATOR_VOICE_ID)

    # Shift auto-detected speaker keys so they start at SPEAKER_01 (never colliding with SPEAKER_00 narrator).
    shifted_keys: Dict[str, str] = {}
    next_num = 1
    for s_meta in diar_result["speakers"]:
        suuid = s_meta["speaker_uuid"]
        if suuid == narrator_spk.speaker_uuid:
            shifted_keys[suuid] = "SPEAKER_00"
            continue
        new_key = f"SPEAKER_{next_num:02d}"
        next_num += 1
        shifted_keys[suuid] = new_key
        s_meta["speaker_key"] = new_key

    for t in diar_result["segments"]:
        if t.get("speaker_uuid") in shifted_keys:
            t["speaker_id"] = shifted_keys[t["speaker_uuid"]]

    for s_meta in diar_result["speakers"]:
        suuid = s_meta["speaker_uuid"]
        if suuid == narrator_spk.speaker_uuid:
            continue
        spk = existing_speakers.get(suuid)
        if spk is None:
            vgroup = s_meta.get("vocal_group", "uncertain")
            pool = FALLBACK_VOICE_POOL.get(vgroup, FALLBACK_VOICE_POOL["uncertain"])
            used_voices.add(narrator_spk.voice_id)
            chosen_voice = dp.default_voice_id or "Hải Đăng"
            if auto_assign_voices:
                cand = next((v for v in pool if v not in used_voices), None)
                chosen_voice = cand if cand else _pick_unused_voice(db, dp, used_voices, fallback=pool[0])
                used_voices.add(chosen_voice)
            spk = DubbingSpeaker(
                dubbing_project_id=dp.id,
                speaker_uuid=suuid,
                speaker_key=s_meta["speaker_key"],
                display_name=f"Người nói {s_meta['speaker_key'].replace('SPEAKER_', '')}",
                provider_id=dp.provider or "vieneu",
                model_id=dp.model_id or "v3-turbo-int8",
                voice_id=chosen_voice,
                default_style=dp.default_style or "neutral",
                speech_rate=dp.default_speech_rate or 1.0,
                volume=1.0,
                status=s_meta["status"],
                confidence=s_meta["confidence"],
                turn_count=s_meta["turn_count"],
                total_speech_seconds=s_meta["total_speech_seconds"],
                embedding_cohesion=s_meta["embedding_cohesion"],
                f0_median_hz=s_meta["f0_median_hz"],
                pitch_band=s_meta["pitch_band"],
                vocal_group=vgroup,
                vocal_group_confidence=s_meta["vocal_group_confidence"],
                is_auto_detected=True,
            )
            db.add(spk)
        else:
            spk.speaker_key = s_meta["speaker_key"]
            spk.turn_count = s_meta["turn_count"]
            spk.total_speech_seconds = s_meta["total_speech_seconds"]
            spk.embedding_cohesion = s_meta["embedding_cohesion"]
            spk.confidence = s_meta["confidence"]
            spk.f0_median_hz = s_meta["f0_median_hz"]
            spk.pitch_band = s_meta["pitch_band"]
            spk.vocal_group = s_meta.get("vocal_group", "uncertain")
            spk.vocal_group_confidence = s_meta.get("vocal_group_confidence", 0.0)
            if spk.status not in {"manual", "merged"}:
                spk.status = s_meta["status"]
            spk.is_auto_detected = True
        active_by_uuid[suuid] = spk

    db.flush()

    for t in diar_result["segments"]:
        db.add(
            SpeakerSegment(
                id=t["id"],
                dubbing_project_id=dp.id,
                project_id=dp.project_id,
                speaker_uuid=t["speaker_uuid"],
                speaker_id=t["speaker_id"],
                start_time=t["start_time"],
                end_time=t["end_time"],
                duration_seconds=t["duration_seconds"],
                confidence=t["confidence"],
                embedding_id=t["embedding_id"],
                rms_energy=t["rms_energy"],
                f0_hz=t["f0_hz"],
                is_anchor=t["is_anchor"],
                is_overlap=t["is_overlap"],
                status=t["status"],
            )
        )
    for em in diar_result["embeddings"]:
        db.add(
            SpeakerEmbedding(
                id=em["id"],
                dubbing_project_id=dp.id,
                speaker_uuid=em["speaker_uuid"],
                segment_id=em["segment_id"],
                start_time=em["start_time"],
                end_time=em["end_time"],
                duration_seconds=em["duration_seconds"],
                rms_energy=em["rms_energy"],
                quality_score=em["quality_score"],
                is_anchor=em["is_anchor"],
                embedding_blob=em["embedding_blob"],
                embedding_dim=em["embedding_dim"],
            )
        )

    sync_subtitles_to_dubbing(db, dp)
    track_id = dp.track_id
    sub_segs = list(
        db.scalars(
            select(SubtitleSegment)
            .where(SubtitleSegment.track_id == track_id)
            .order_by(SubtitleSegment.segment_index)
        ).all()
    ) if track_id else []
    cue_dicts = [
        {"id": s.id, "start_seconds": s.start_seconds, "end_seconds": s.end_seconds}
        for s in sub_segs
    ]
    cue_maps = map_turns_to_subtitles(diar_result["segments"], cue_dicts)
    map_by_sub = {m["subtitle_segment_id"]: m for m in cue_maps}

    dub_segs = list(
        db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)).all()
    )
    sub_by_id = {s.id: s for s in sub_segs}

    # Unassigned/ambiguous cues route directly to protected SPEAKER_00 ('Người kể chuyện').
    default_fallback_spk: Optional[DubbingSpeaker] = narrator_spk

    ambiguous_cues = 0
    assigned_cues = 0
    for ds in dub_segs:
        if ds.diarization_status == "manual":
            continue
        m = map_by_sub.get(ds.subtitle_segment_id)
        if not m:
            continue
        ds.diarization_turn_id = m["diarization_turn_id"]
        ds.diarization_confidence = m["confidence"]
        ds.multi_speaker_overlap = bool(m["multi_speaker_overlap"])
        sub = sub_by_id.get(ds.subtitle_segment_id)
        if m["speaker_uuid"]:
            # Low-confidence (needs_review) cues are auto-accepted without forcing manual review.
            ds.diarization_status = "auto_accepted"
            ds.speaker_uuid = m["speaker_uuid"]
            ds.speaker_id = m["speaker_id"]
            if sub is not None:
                sub.speaker_id = m["speaker_id"]
            assigned_cues += 1
        elif default_fallback_spk is not None:
            ds.diarization_status = "auto_accepted"
            ds.speaker_uuid = default_fallback_spk.speaker_uuid
            ds.speaker_id = default_fallback_spk.speaker_key
            if sub is not None:
                sub.speaker_id = default_fallback_spk.speaker_key
            ambiguous_cues += 1
        else:
            ds.diarization_status = "ambiguous"
            ds.speaker_uuid = None
            ds.speaker_id = None
            if sub is not None:
                sub.speaker_id = None
            ambiguous_cues += 1

    if len(active_by_uuid) > 1:
        dp.mode = "multi_speaker"

    # Also make sure persist_diarization_result picks speaker #0 display name safely without collisions
    db.flush()
    replayed = replay_corrections(db, dp.id)
    pruned = _prune_empty_speakers(db, dp.id)
    if pruned:
        active_uuids_now = {
            s.speaker_uuid
            for s in db.scalars(
                select(DubbingSpeaker).where(
                    DubbingSpeaker.dubbing_project_id == dp.id,
                    DubbingSpeaker.status != "merged",
                )
            ).all()
        }
        active_by_uuid = {k: v for k, v in active_by_uuid.items() if k in active_uuids_now}
    try:
        from app.services.voice_recommender import recommend_voices_for_project
        recommend_voices_for_project(db, dp.project_id, apply_to_unlocked=auto_assign_voices)
    except Exception:
        pass
    # Final distinct-voice & gender-alignment sweep across all unlocked AI speakers (excluding SPEAKER_00)
    if auto_assign_voices:
        from app.providers.tts.voice_registry import list_all_voices
        _vres = list_all_voices(db, project_id=dp.project_id)
        _vlist = _vres.get("voices", []) if isinstance(_vres, dict) else list(_vres)
        _vg_map = {str(v.get("voice_id")): str(v.get("gender") or "").lower() for v in _vlist}
        seen_v: set[str] = {narrator_spk.voice_id}
        for sp in active_by_uuid.values():
            if sp.speaker_key != "SPEAKER_00" and getattr(sp, "voice_locked", False) and sp.voice_id:
                seen_v.add(sp.voice_id)
        for sp in sorted(active_by_uuid.values(), key=lambda x: x.speaker_key):
            if sp.speaker_key == "SPEAKER_00" or getattr(sp, "voice_locked", False):
                continue
            want_g = "female" if sp.vocal_group == "female_like" else ("male" if sp.vocal_group == "male_like" else None)
            cur_g = _vg_map.get(sp.voice_id or "")
            bad_gender = bool(want_g and cur_g and cur_g != want_g)
            if not sp.voice_id or sp.voice_id in seen_v or bad_gender:
                if want_g:
                    cands = [str(v.get("voice_id")) for v in _vlist if str(v.get("gender") or "").lower() == want_g and str(v.get("voice_id")) not in seen_v and str(v.get("voice_id")) != NARRATOR_VOICE_ID]
                    if cands:
                        sp.voice_id = cands[0]
                    elif not sp.voice_id or sp.voice_id in seen_v:
                        sp.voice_id = _pick_unused_voice(db, dp, seen_v, fallback=sp.voice_id or "Hải Đăng")
                else:
                    sp.voice_id = _pick_unused_voice(db, dp, seen_v, fallback=sp.voice_id or "Hải Đăng")
            seen_v.add(sp.voice_id)
    _apply_voice_priority_all(db, dp)
    sync_subtitles_to_dubbing(db, dp)

    return {
        "assigned_cues": assigned_cues,
        "ambiguous_cues": ambiguous_cues,
        "total_cues": len(dub_segs),
        "replayed_corrections": replayed,
    }


def _apply_voice_priority_all(db: Session, dp: DubbingProject) -> None:
    speakers_by_uuid = {
        sp.speaker_uuid: sp
        for sp in db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id)).all()
    }
    segs = db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)).all()
    multi_states_by_sub = {
        st.subtitle_segment_id: st
        for st in db.scalars(
            select(DubbingSegmentState).where(
                DubbingSegmentState.dubbing_project_id == dp.id,
                DubbingSegmentState.mode == "multi_speaker",
            )
        ).all()
    }
    for seg in segs:
        sp = speakers_by_uuid.get(seg.speaker_uuid) if seg.speaker_uuid else None
        eff_voice, _ = resolve_effective_voice(seg, sp, dp)
        seg.voice_id = eff_voice
        st = multi_states_by_sub.get(seg.subtitle_segment_id)
        if st is not None:
            if st.voice_id != eff_voice:
                st.voice_id = eff_voice
                # Invalidate stale audio/cache so Step 2 matches Step 1 immediately
                if st.synced_audio_path:
                    try:
                        p = Path(st.synced_audio_path)
                        if p.is_file():
                            p.unlink(missing_ok=True)
                    except OSError:
                        pass
                st.synced_audio_path = None
                st.audio_asset_path = None
                st.cache_key = None
                st.audio_duration_ms = None
                st.effective_start_ms = None
                st.effective_end_ms = None
                st.sync_warning = None
                st.error_message = None
                if st.generation_status != "SKIPPED":
                    st.generation_status = "PENDING"
    db.flush()


def _snapshot_project_state(db: Session, dp_id: str) -> Dict[str, Any]:
    speakers = db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp_id)).all()
    segs = db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp_id)).all()
    turns = db.scalars(select(SpeakerSegment).where(SpeakerSegment.dubbing_project_id == dp_id)).all()
    return {
        "speakers": [
            {
                "id": s.id,
                "speaker_uuid": s.speaker_uuid,
                "speaker_key": s.speaker_key,
                "display_name": s.display_name,
                "voice_id": s.voice_id,
                "default_style": s.default_style,
                "speech_rate": s.speech_rate,
                "volume": s.volume,
                "status": s.status,
                "merged_into_uuid": s.merged_into_uuid,
                "turn_count": s.turn_count,
                "total_speech_seconds": s.total_speech_seconds,
            }
            for s in speakers
        ],
        "segments": [
            {
                "id": g.id,
                "subtitle_segment_id": g.subtitle_segment_id,
                "speaker_uuid": g.speaker_uuid,
                "speaker_id": g.speaker_id,
                "voice_id": g.voice_id,
                "voice_override_id": g.voice_override_id,
                "diarization_status": g.diarization_status,
            }
            for g in segs
        ],
        "turn_links": [
            {"id": t.id, "speaker_uuid": t.speaker_uuid, "speaker_id": t.speaker_id, "status": t.status}
            for t in turns
        ],
    }


def _restore_project_snapshot(db: Session, dp: DubbingProject, snap: Dict[str, Any]) -> None:
    snap_spk_by_uuid = {x["speaker_uuid"]: x for x in snap.get("speakers", [])}
    cur_spk_by_uuid = {
        s.speaker_uuid: s
        for s in db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id)).all()
    }
    for suuid, sobj in list(cur_spk_by_uuid.items()):
        if suuid not in snap_spk_by_uuid:
            db.delete(sobj)
    for suuid, data in snap_spk_by_uuid.items():
        sobj = cur_spk_by_uuid.get(suuid)
        if sobj is None:
            sobj = DubbingSpeaker(
                id=data.get("id") or str(uuid.uuid4()),
                speaker_uuid=suuid,
                dubbing_project_id=dp.id,
                speaker_key=data["speaker_key"],
                display_name=data["display_name"],
                voice_id=data["voice_id"],
            )
            db.add(sobj)
        sobj.display_name = data["display_name"]
        sobj.voice_id = data["voice_id"]
        sobj.default_style = data.get("default_style", sobj.default_style)
        sobj.speech_rate = float(data.get("speech_rate", sobj.speech_rate))
        sobj.volume = float(data.get("volume", sobj.volume))
        sobj.status = data.get("status", sobj.status)
        sobj.merged_into_uuid = data.get("merged_into_uuid")
        sobj.turn_count = int(data.get("turn_count", sobj.turn_count))
        sobj.total_speech_seconds = float(data.get("total_speech_seconds", sobj.total_speech_seconds))

    snap_segs = {x["id"]: x for x in snap.get("segments", [])}
    cur_segs = db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)).all()
    sub_by_id = {
        s.id: s
        for s in db.scalars(select(SubtitleSegment).where(SubtitleSegment.project_id == dp.project_id)).all()
    }
    for g in cur_segs:
        d = snap_segs.get(g.id)
        if not d:
            continue
        g.speaker_uuid = d["speaker_uuid"]
        g.speaker_id = d["speaker_id"]
        g.voice_id = d["voice_id"]
        g.voice_override_id = d["voice_override_id"]
        g.diarization_status = d["diarization_status"]
        sub = sub_by_id.get(g.subtitle_segment_id)
        if sub is not None:
            sub.speaker_id = d["speaker_id"]

    snap_turns = {x["id"]: x for x in snap.get("turn_links", [])}
    for t in db.scalars(select(SpeakerSegment).where(SpeakerSegment.dubbing_project_id == dp.id)).all():
        d = snap_turns.get(t.id)
        if d:
            t.speaker_uuid = d["speaker_uuid"]
            t.speaker_id = d["speaker_id"]
            t.status = d["status"]

    db.flush()
    sync_subtitles_to_dubbing(db, dp)


def _record_correction(
    db: Session,
    dp: DubbingProject,
    *,
    op_type: str,
    summary: str,
    before_snap: Dict[str, Any],
    after_snap: Dict[str, Any],
    target_uuid: Optional[str] = None,
    secondary_uuid: Optional[str] = None,
    subtitle_segment_id: Optional[str] = None,
    payload: Optional[Dict[str, Any]] = None,
) -> SpeakerCorrection:
    rec = SpeakerCorrection(
        dubbing_project_id=dp.id,
        project_id=dp.project_id,
        operation_type=op_type,
        target_speaker_uuid=target_uuid,
        secondary_speaker_uuid=secondary_uuid,
        subtitle_segment_id=subtitle_segment_id,
        summary=summary,
        payload_json=json.dumps(payload or {}, ensure_ascii=False),
        before_snapshot_json=json.dumps(before_snap, ensure_ascii=False),
        after_snapshot_json=json.dumps(after_snap, ensure_ascii=False),
        is_undone=False,
    )
    db.add(rec)
    db.flush()
    return rec


def _get_speaker_by_uuid(db: Session, dp_id: str, speaker_uuid: str) -> DubbingSpeaker:
    sp = db.scalar(
        select(DubbingSpeaker).where(
            DubbingSpeaker.dubbing_project_id == dp_id,
            DubbingSpeaker.speaker_uuid == speaker_uuid,
        )
    )
    if not sp:
        raise ValidationError(f"Không tìm thấy người nói với UUID {speaker_uuid}.")
    return sp


def _recompute_speaker_stats(db: Session, dp_id: str) -> None:
    speakers = db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp_id)).all()
    turns = db.scalars(select(SpeakerSegment).where(SpeakerSegment.dubbing_project_id == dp_id)).all()
    cnt: Dict[str, int] = defaultdict(int)
    sec: Dict[str, float] = defaultdict(float)
    for t in turns:
        if t.speaker_uuid:
            cnt[t.speaker_uuid] += 1
            sec[t.speaker_uuid] += float(t.duration_seconds or 0.0)
    for sp in speakers:
        if sp.status == "merged":
            continue
        sp.turn_count = cnt.get(sp.speaker_uuid, 0)
        sp.total_speech_seconds = round(sec.get(sp.speaker_uuid, 0.0), 2)
    db.flush()


def _ensure_unique_speaker_name(
    db: Session,
    dp_id: str,
    display_name: str,
    *,
    exclude_uuid: Optional[str] = None,
) -> None:
    norm = display_name.strip().lower()
    existing = db.scalars(
        select(DubbingSpeaker).where(
            DubbingSpeaker.dubbing_project_id == dp_id,
            DubbingSpeaker.status != "merged",
            DubbingSpeaker.speaker_key != "default_speaker",
        )
    ).all()
    for sp in existing:
        if exclude_uuid and sp.speaker_uuid == exclude_uuid:
            continue
        if (sp.display_name or "").strip().lower() == norm:
            raise ValidationError(f"Tên người nói '{display_name.strip()}' đã tồn tại. Vui lòng chọn tên khác.")


def _pick_unused_voice(db: Session, dp: DubbingProject, used_voices: set[str], fallback: str = "Hải Đăng") -> str:
    from app.providers.tts.voice_registry import list_all_voices

    blocked = set(used_voices) | {NARRATOR_VOICE_ID}
    try:
        res = list_all_voices(db, project_id=dp.project_id, include_presets=True, include_disabled=False)
        pool = [str(v["voice_id"]) for v in (res.get("voices") or []) if v.get("voice_id")]
    except Exception:
        pool = []
    if not pool:
        pool = FALLBACK_VOICE_POOL["male_like"] + FALLBACK_VOICE_POOL["female_like"]
    for vid in pool:
        if vid not in blocked:
            return vid
    return fallback if fallback != NARRATOR_VOICE_ID else "Hải Đăng"


def rename_speaker(db: Session, project_id: str, speaker_uuid: str, display_name: str) -> Dict[str, Any]:
    cleaned = (display_name or "").strip()
    if not cleaned:
        raise ValidationError("Tên người nói không được để trống.")
    dp = ensure_dubbing_project(db, project_id)
    sp = _get_speaker_by_uuid(db, dp.id, speaker_uuid)
    _ensure_unique_speaker_name(db, dp.id, cleaned, exclude_uuid=speaker_uuid)
    before = _snapshot_project_state(db, dp.id)
    old_name = sp.display_name
    sp.display_name = cleaned
    sp.status = "manual"
    db.flush()
    after = _snapshot_project_state(db, dp.id)
    _record_correction(
        db,
        dp,
        op_type="rename",
        summary=f"Đổi tên '{old_name}' → '{cleaned}'",
        before_snap=before,
        after_snap=after,
        target_uuid=speaker_uuid,
        payload={"display_name": cleaned},
    )
    return build_speaker_state_payload(db, dp)


def set_speaker_voice(
    db: Session,
    project_id: str,
    speaker_uuid: str,
    *,
    voice_id: Optional[str] = None,
    style: Optional[str] = None,
    speech_rate: Optional[float] = None,
    volume: Optional[float] = None,
) -> Dict[str, Any]:
    """Update speaker default voice; preserves explicit per-segment voice overrides!"""
    dp = ensure_dubbing_project(db, project_id)
    sp = _get_speaker_by_uuid(db, dp.id, speaker_uuid)
    before = _snapshot_project_state(db, dp.id)
    old_voice = sp.voice_id

    if voice_id is not None and voice_id.strip():
        vid = voice_id.strip()
        if sp.speaker_key == "SPEAKER_00":
            if vid != NARRATOR_VOICE_ID:
                raise ValidationError(f"SPEAKER_00 (Người kể chuyện) cố định giọng '{NARRATOR_VOICE_ID}', không thể thay đổi.")
        else:
            if vid == NARRATOR_VOICE_ID:
                raise ValidationError(f"Giọng '{NARRATOR_VOICE_ID}' được dành riêng cho SPEAKER_00 (Người kể chuyện).")
            other_using = db.scalar(
                select(DubbingSpeaker).where(
                    DubbingSpeaker.dubbing_project_id == dp.id,
                    DubbingSpeaker.status != "merged",
                    DubbingSpeaker.speaker_key != "default_speaker",
                    DubbingSpeaker.speaker_uuid != sp.speaker_uuid,
                    DubbingSpeaker.voice_id == vid,
                )
            )
            if other_using is not None:
                raise ValidationError(f"Giọng '{vid}' đã được dùng bởi '{other_using.display_name}'. Vui lòng chọn giọng khác.")
        cloned_row = db.scalar(select(TTSVoice).where(TTSVoice.voice_id == vid))
        if cloned_row and cloned_row.project_id and cloned_row.project_id != project_id and not cloned_row.allow_global_reuse:
            raise ValidationError("Giọng clone thuộc dự án khác và chưa cho phép dùng chung.")
        sp.voice_id = vid
        sp.reference_audio_path = cloned_row.reference_audio_path if cloned_row else None
    if style is not None:
        sp.default_style = style.strip() or sp.default_style
    if speech_rate is not None:
        sp.speech_rate = max(0.75, min(1.5, float(speech_rate)))
    if volume is not None:
        sp.volume = max(0.0, min(2.0, float(volume)))

    dp.mode = "multi_speaker"
    db.flush()
    _apply_voice_priority_all(db, dp)
    sync_subtitles_to_dubbing(db, dp)
    after = _snapshot_project_state(db, dp.id)
    _record_correction(
        db,
        dp,
        op_type="set_voice",
        summary=f"Đổi giọng '{sp.display_name}': {old_voice} → {sp.voice_id}",
        before_snap=before,
        after_snap=after,
        target_uuid=speaker_uuid,
        payload={
            "voice_id": sp.voice_id,
            "default_style": sp.default_style,
            "speech_rate": sp.speech_rate,
            "volume": sp.volume,
        },
    )
    return build_speaker_state_payload(db, dp)


def confirm_speaker_voice(
    db: Session,
    project_id: str,
    speaker_uuid: str,
    voice_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Confirm & lock a speaker's voice (uses recommended_voice_id if voice_id omitted)."""
    dp = ensure_dubbing_project(db, project_id)
    sp = _get_speaker_by_uuid(db, dp.id, speaker_uuid)
    chosen = (voice_id or "").strip() or (sp.recommended_voice_id or "").strip() or (sp.voice_id or "").strip()
    if not chosen:
        raise ValidationError("Chưa có giọng đọc nào để xác nhận cho người nói này.")
    res = set_speaker_voice(db, project_id, speaker_uuid, voice_id=chosen)
    return res


def set_segment_voice_override(
    db: Session,
    project_id: str,
    subtitle_segment_id: str,
    voice_id: Optional[str],
) -> Dict[str, Any]:
    """Priority #1 override: per-sentence voice unaffected by future speaker voice changes."""
    dp = ensure_dubbing_project(db, project_id)
    seg = db.scalar(
        select(DubbingSegment).where(
            DubbingSegment.dubbing_project_id == dp.id,
            DubbingSegment.subtitle_segment_id == subtitle_segment_id,
        )
    )
    if not seg:
        raise ValidationError("Không tìm thấy câu thoại tương ứng.")
    before = _snapshot_project_state(db, dp.id)
    cleaned = (voice_id or "").strip() or None
    sp = (
        db.scalar(
            select(DubbingSpeaker).where(
                DubbingSpeaker.dubbing_project_id == dp.id,
                DubbingSpeaker.speaker_uuid == seg.speaker_uuid,
            )
        )
        if seg.speaker_uuid
        else None
    )
    if sp is not None and sp.speaker_key == "SPEAKER_00":
        if cleaned is not None:
            raise ValidationError(f"Câu thuộc SPEAKER_00 (Người kể chuyện) cố định giọng '{NARRATOR_VOICE_ID}', không thể đổi giọng riêng.")
    elif cleaned == NARRATOR_VOICE_ID:
        raise ValidationError(f"Giọng '{NARRATOR_VOICE_ID}' được dành riêng cho SPEAKER_00 (Người kể chuyện).")
    seg.voice_override_id = cleaned
    eff_voice, _ = resolve_effective_voice(seg, sp, dp)
    seg.voice_id = eff_voice
    db.flush()
    after = _snapshot_project_state(db, dp.id)
    _record_correction(
        db,
        dp,
        op_type="set_segment_voice",
        summary=(
            f"Gán giọng riêng câu #{seg.segment_index} → {cleaned}"
            if cleaned
            else f"Gỡ giọng riêng câu #{seg.segment_index} (quay về giọng người nói)"
        ),
        before_snap=before,
        after_snap=after,
        target_uuid=seg.speaker_uuid,
        subtitle_segment_id=subtitle_segment_id,
        payload={"voice_override_id": cleaned},
    )
    return build_speaker_state_payload(db, dp)


def assign_segment_speaker(
    db: Session,
    project_id: str,
    subtitle_segment_id: str,
    speaker_uuid: Optional[str],
) -> Dict[str, Any]:
    """Assign (or unassign to ambiguous when None) a speaker UUID to one subtitle cue without re-translating."""
    dp = ensure_dubbing_project(db, project_id)
    seg = db.scalar(
        select(DubbingSegment).where(
            DubbingSegment.dubbing_project_id == dp.id,
            DubbingSegment.subtitle_segment_id == subtitle_segment_id,
        )
    )
    if not seg:
        raise ValidationError("Không tìm thấy câu thoại trong dự án.")
    sub = db.get(SubtitleSegment, subtitle_segment_id)
    sp: Optional[DubbingSpeaker] = None
    if speaker_uuid:
        sp = _get_speaker_by_uuid(db, dp.id, speaker_uuid)
        if sp.status == "merged" and sp.merged_into_uuid:
            sp = _get_speaker_by_uuid(db, dp.id, sp.merged_into_uuid)

    before = _snapshot_project_state(db, dp.id)
    if sp is not None:
        seg.speaker_uuid = sp.speaker_uuid
        seg.speaker_id = sp.speaker_key
        seg.diarization_status = "manual"
        # Enforce SPEAKER_00 rule: clear any override when moving a sentence into SPEAKER_00.
        if sp.speaker_key == "SPEAKER_00" and seg.voice_override_id:
            seg.voice_override_id = None
        if sub is not None:
            sub.speaker_id = sp.speaker_key
        summary = f"Gán câu #{seg.segment_index} → '{sp.display_name}'"
    else:
        seg.speaker_uuid = None
        seg.speaker_id = None
        seg.diarization_status = "ambiguous"
        if sub is not None:
            sub.speaker_id = None
        summary = f"Đánh dấu câu #{seg.segment_index} là chưa xác định (ambiguous)"

    eff_voice, _ = resolve_effective_voice(seg, sp, dp)
    seg.voice_id = eff_voice
    db.flush()
    _prune_empty_speakers(db, dp.id)
    after = _snapshot_project_state(db, dp.id)
    _record_correction(
        db,
        dp,
        op_type="assign_segment" if sp is not None else "mark_ambiguous",
        summary=summary,
        before_snap=before,
        after_snap=after,
        target_uuid=sp.speaker_uuid if sp else None,
        subtitle_segment_id=subtitle_segment_id,
        payload={"speaker_uuid": sp.speaker_uuid if sp else None},
    )
    return build_speaker_state_payload(db, dp)


def merge_speakers(db: Session, project_id: str, source_uuid: str, target_uuid: str) -> Dict[str, Any]:
    """Merge source speaker into target speaker; preserves ALL per-segment voice overrides."""
    if source_uuid == target_uuid:
        raise ValidationError("Không thể gộp một người nói vào chính mình.")
    dp = ensure_dubbing_project(db, project_id)
    src = _get_speaker_by_uuid(db, dp.id, source_uuid)
    dst = _get_speaker_by_uuid(db, dp.id, target_uuid)
    if src.speaker_key == "SPEAKER_00":
        raise ValidationError("Không thể gộp hoặc xóa SPEAKER_00 (Người kể chuyện mặc định).")
    if src.status == "merged":
        raise ValidationError("Người nói nguồn đã được gộp trước đó.")
    if dst.status == "merged":
        raise ValidationError("Người nói đích đã bị gộp — hãy chọn người nói đang hoạt động.")

    before = _snapshot_project_state(db, dp.id)
    sub_by_id = {
        s.id: s
        for s in db.scalars(select(SubtitleSegment).where(SubtitleSegment.project_id == dp.project_id)).all()
    }
    moved = 0
    for seg in db.scalars(
        select(DubbingSegment).where(
            DubbingSegment.dubbing_project_id == dp.id,
            DubbingSegment.speaker_uuid == src.speaker_uuid,
        )
    ).all():
        seg.speaker_uuid = dst.speaker_uuid
        seg.speaker_id = dst.speaker_key
        seg.diarization_status = "manual"
        if dst.speaker_key == "SPEAKER_00" and seg.voice_override_id:
            seg.voice_override_id = None
        eff_voice, _ = resolve_effective_voice(seg, dst, dp)
        seg.voice_id = eff_voice
        sub = sub_by_id.get(seg.subtitle_segment_id)
        if sub is not None:
            sub.speaker_id = dst.speaker_key
        moved += 1

    for t in db.scalars(
        select(SpeakerSegment).where(
            SpeakerSegment.dubbing_project_id == dp.id,
            SpeakerSegment.speaker_uuid == src.speaker_uuid,
        )
    ).all():
        t.speaker_uuid = dst.speaker_uuid
        t.speaker_id = dst.speaker_key

    for em in db.scalars(
        select(SpeakerEmbedding).where(
            SpeakerEmbedding.dubbing_project_id == dp.id,
            SpeakerEmbedding.speaker_uuid == src.speaker_uuid,
        )
    ).all():
        em.speaker_uuid = dst.speaker_uuid

    src.status = "merged"
    src.merged_into_uuid = dst.speaker_uuid
    dst.status = "manual"
    _recompute_speaker_stats(db, dp.id)
    after = _snapshot_project_state(db, dp.id)
    _record_correction(
        db,
        dp,
        op_type="merge",
        summary=f"Gộp '{src.display_name}' vào '{dst.display_name}' ({moved} câu)",
        before_snap=before,
        after_snap=after,
        target_uuid=dst.speaker_uuid,
        secondary_uuid=src.speaker_uuid,
        payload={"source_uuid": source_uuid, "target_uuid": target_uuid},
    )
    return build_speaker_state_payload(db, dp)


def split_speaker(
    db: Session,
    project_id: str,
    source_uuid: str,
    subtitle_segment_ids: List[str],
    *,
    new_display_name: Optional[str] = None,
    new_voice_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Split selected subtitle cues from source speaker into a brand-new immutable speaker_uuid."""
    if not subtitle_segment_ids:
        raise ValidationError("Hãy chọn ít nhất 1 câu thoại để tách sang người nói mới.")
    dp = ensure_dubbing_project(db, project_id)
    src = _get_speaker_by_uuid(db, dp.id, source_uuid)
    id_set = set(subtitle_segment_ids)

    all_speakers = db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id)).all()
    active_existing = [s for s in all_speakers if s.status != "merged" and s.speaker_key != "default_speaker"]
    used_voices = {s.voice_id for s in active_existing if s.voice_id}
    existing_names = {(s.display_name or "").strip().lower() for s in active_existing}

    next_idx = max(
        (int(s.speaker_key.replace("SPEAKER_", "")) for s in all_speakers if s.speaker_key.startswith("SPEAKER_") and s.speaker_key.replace("SPEAKER_", "").isdigit()),
        default=0,
    ) + 1
    new_key = f"SPEAKER_{next_idx:02d}"
    new_uuid = str(uuid.uuid4())

    req_name = (new_display_name or "").strip()
    if req_name:
        _ensure_unique_speaker_name(db, dp.id, req_name)
        chosen_name = req_name
    else:
        chosen_name = f"Người nói {next_idx:02d}"
        bump = next_idx
        while chosen_name.lower() in existing_names:
            bump += 1
            chosen_name = f"Người nói {bump:02d}"

    req_voice = (new_voice_id or "").strip()
    if req_voice and req_voice != NARRATOR_VOICE_ID and req_voice not in used_voices:
        chosen_voice = req_voice
    else:
        chosen_voice = _pick_unused_voice(db, dp, used_voices | {NARRATOR_VOICE_ID}, fallback="Hải Đăng")

    before = _snapshot_project_state(db, dp.id)
    new_spk = DubbingSpeaker(
        dubbing_project_id=dp.id,
        speaker_uuid=new_uuid,
        speaker_key=new_key,
        display_name=chosen_name,
        provider_id=dp.provider or "vieneu",
        model_id=dp.model_id or "v3-turbo-int8",
        voice_id=chosen_voice,
        default_style=src.default_style,
        speech_rate=src.speech_rate,
        volume=src.volume,
        status="manual",
        is_auto_detected=False,
        voice_locked=True,
    )
    db.add(new_spk)
    db.flush()

    sub_by_id = {
        s.id: s
        for s in db.scalars(select(SubtitleSegment).where(SubtitleSegment.project_id == dp.project_id)).all()
    }
    moved = 0
    moved_turn_ids: set[str] = set()
    for seg in db.scalars(
        select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)
    ).all():
        if seg.subtitle_segment_id not in id_set:
            continue
        seg.speaker_uuid = new_uuid
        seg.speaker_id = new_key
        seg.diarization_status = "manual"
        if seg.diarization_turn_id:
            moved_turn_ids.add(seg.diarization_turn_id)
        eff_voice, _ = resolve_effective_voice(seg, new_spk, dp)
        seg.voice_id = eff_voice
        sub = sub_by_id.get(seg.subtitle_segment_id)
        if sub is not None:
            sub.speaker_id = new_key
        moved += 1

    if moved == 0:
        db.delete(new_spk)
        db.flush()
        raise ValidationError("Không có câu thoại hợp lệ nào khớp để tách.")

    for t in db.scalars(select(SpeakerSegment).where(SpeakerSegment.dubbing_project_id == dp.id)).all():
        if t.id in moved_turn_ids:
            t.speaker_uuid = new_uuid
            t.speaker_id = new_key

    dp.mode = "multi_speaker"
    _recompute_speaker_stats(db, dp.id)
    after = _snapshot_project_state(db, dp.id)
    _record_correction(
        db,
        dp,
        op_type="split",
        summary=f"Tách {moved} câu từ '{src.display_name}' → '{new_spk.display_name}'",
        before_snap=before,
        after_snap=after,
        target_uuid=new_uuid,
        secondary_uuid=src.speaker_uuid,
        payload={
            "source_uuid": source_uuid,
            "new_uuid": new_uuid,
            "subtitle_segment_ids": sorted(id_set),
            "display_name": new_spk.display_name,
            "voice_id": chosen_voice,
        },
    )
    return build_speaker_state_payload(db, dp)


def undo_last_correction(db: Session, project_id: str) -> Dict[str, Any]:
    dp = ensure_dubbing_project(db, project_id)
    last = db.scalar(
        select(SpeakerCorrection)
        .where(
            SpeakerCorrection.dubbing_project_id == dp.id,
            SpeakerCorrection.is_undone.is_(False),
        )
        .order_by(SpeakerCorrection.created_at.desc())
    )
    if not last:
        raise ValidationError("Không có thao tác chỉnh sửa nào để hoàn tác (Undo).")
    snap = json.loads(last.before_snapshot_json or "{}")
    _restore_project_snapshot(db, dp, snap)
    last.is_undone = True
    db.flush()
    state = build_speaker_state_payload(db, dp)
    state["undone_operation"] = {"id": last.id, "operation_type": last.operation_type, "summary": last.summary}
    return state


def replay_corrections(db: Session, dp_id: str) -> Dict[str, Any]:
    """Safely replay active UUID-keyed corrections after diarization rerun."""
    dp = db.get(DubbingProject, dp_id)
    if not dp:
        return {"applied": 0, "skipped_missing_uuid": 0}
    ops = list(
        db.scalars(
            select(SpeakerCorrection)
            .where(
                SpeakerCorrection.dubbing_project_id == dp_id,
                SpeakerCorrection.is_undone.is_(False),
            )
            .order_by(SpeakerCorrection.created_at.asc())
        ).all()
    )
    applied = 0
    skipped = 0
    for op in ops:
        payload = json.loads(op.payload_json or "{}")
        t_uuid = op.target_speaker_uuid
        try:
            if op.operation_type == "rename" and t_uuid:
                sp = _get_speaker_by_uuid(db, dp_id, t_uuid)
                sp.display_name = payload.get("display_name") or sp.display_name
                sp.status = "manual"
                applied += 1
            elif op.operation_type == "set_voice" and t_uuid:
                sp = _get_speaker_by_uuid(db, dp_id, t_uuid)
                req_vid = payload.get("voice_id")
                if sp.speaker_key == "SPEAKER_00":
                    # Never replay historical voice changes against protected SPEAKER_00 narrator.
                    sp.voice_id = NARRATOR_VOICE_ID
                    skipped += 1
                elif req_vid and req_vid != NARRATOR_VOICE_ID:
                    sp.voice_id = req_vid
                    applied += 1
                else:
                    skipped += 1
            elif op.operation_type == "set_segment_voice" and op.subtitle_segment_id:
                seg = db.scalar(
                    select(DubbingSegment).where(
                        DubbingSegment.dubbing_project_id == dp_id,
                        DubbingSegment.subtitle_segment_id == op.subtitle_segment_id,
                    )
                )
                req_ov = payload.get("voice_override_id")
                if not seg:
                    skipped += 1
                elif seg.speaker_id == "SPEAKER_00":
                    # Narrator sentences stay fixed to NARRATOR_VOICE_ID.
                    seg.voice_override_id = None
                    skipped += 1
                elif req_ov == NARRATOR_VOICE_ID:
                    skipped += 1
                else:
                    seg.voice_override_id = req_ov
                    applied += 1
            elif op.operation_type in {"assign_segment", "mark_ambiguous"} and op.subtitle_segment_id:
                seg = db.scalar(
                    select(DubbingSegment).where(
                        DubbingSegment.dubbing_project_id == dp_id,
                        DubbingSegment.subtitle_segment_id == op.subtitle_segment_id,
                    )
                )
                if not seg:
                    skipped += 1
                    continue
                if op.operation_type == "mark_ambiguous":
                    # Route historical ambiguous marks straight to SPEAKER_00 (never leave unassigned).
                    sp00 = db.scalar(
                        select(DubbingSpeaker).where(
                            DubbingSpeaker.dubbing_project_id == dp_id,
                            DubbingSpeaker.speaker_key == "SPEAKER_00",
                            DubbingSpeaker.status != "merged",
                        )
                    )
                    if sp00 is not None:
                        seg.speaker_uuid = sp00.speaker_uuid
                        seg.speaker_id = sp00.speaker_key
                        seg.diarization_status = "auto_accepted"
                        seg.voice_override_id = None
                    applied += 1
                elif t_uuid:
                    sp = _get_speaker_by_uuid(db, dp_id, t_uuid)
                    seg.speaker_uuid = sp.speaker_uuid
                    seg.speaker_id = sp.speaker_key
                    seg.diarization_status = "manual"
                    if sp.speaker_key == "SPEAKER_00":
                        seg.voice_override_id = None
                    applied += 1
            else:
                skipped += 1
        except ValidationError:
            skipped += 1
    db.flush()
    return {"applied": applied, "skipped_missing_uuid": skipped}


def migrate_legacy_character_corrections(
    db: Session,
    project_id: str,
    legacy_json_path: Path,
) -> Dict[str, Any]:
    """Audit legacy CHAR_XXX prototype corrections without blindly mapping them to speaker UUIDs."""
    if not legacy_json_path.is_file():
        return {"found": False, "migrated_safe": 0, "needs_review": 0, "items": []}
    raw = json.loads(legacy_json_path.read_text(encoding="utf-8"))
    ops = raw.get("operations", []) if isinstance(raw, dict) else []
    review_items = [
        {
            "legacy_type": op.get("type"),
            "legacy_character_id": op.get("character_id") or op.get("source_character_id"),
            "legacy_target": op.get("display_name") or op.get("target_character_id") or op.get("voice_id"),
            "status": "needs_manual_review",
            "reason": "Không tự động ánh xạ CHAR_XXX (hình ảnh cũ) sang SPEAKER UUID (âm thanh mới).",
        }
        for op in ops
    ]
    return {
        "found": True,
        "source_file": str(legacy_json_path),
        "total_legacy_ops": len(ops),
        "migrated_safe": 0,
        "needs_review": len(review_items),
        "items": review_items,
    }


def build_speaker_state_payload(db: Session, dp: DubbingProject) -> Dict[str, Any]:
    model_info = check_speaker_models()
    speakers_all = list(
        db.scalars(
            select(DubbingSpeaker)
            .where(DubbingSpeaker.dubbing_project_id == dp.id)
            .order_by(DubbingSpeaker.speaker_key)
        ).all()
    )
    turns = list(
        db.scalars(
            select(SpeakerSegment)
            .where(SpeakerSegment.dubbing_project_id == dp.id)
            .order_by(SpeakerSegment.start_time)
        ).all()
    )
    segs = list(
        db.scalars(
            select(DubbingSegment)
            .where(DubbingSegment.dubbing_project_id == dp.id)
            .order_by(DubbingSegment.segment_index)
        ).all()
    )
    non_merged = [s for s in speakers_all if s.status != "merged"]
    # Never show the internal 'default_speaker' placeholder in the multi-speaker panel;
    # start completely empty until AI diarization runs or the user clicks '+ Thêm người nói'.
    active_speakers = [
        s for s in non_merged
        if s.speaker_key != "default_speaker"
        and (s.is_auto_detected or s.speaker_key.startswith("SPEAKER_"))
    ]
    corrections = list(
        db.scalars(
            select(SpeakerCorrection)
            .where(SpeakerCorrection.dubbing_project_id == dp.id)
            .order_by(SpeakerCorrection.created_at.desc())
            .limit(30)
        ).all()
    )
    latest_job = db.scalar(
        select(SpeakerJob)
        .where(SpeakerJob.dubbing_project_id == dp.id)
        .order_by(SpeakerJob.created_at.desc())
    )

    turns_by_uuid: Dict[str, List[SpeakerSegment]] = defaultdict(list)
    for t in turns:
        if t.speaker_uuid:
            turns_by_uuid[t.speaker_uuid].append(t)

    segs_by_uuid: Dict[str, List[DubbingSegment]] = defaultdict(list)
    review_queue: List[Dict[str, Any]] = []
    for g in segs:
        if g.speaker_uuid:
            segs_by_uuid[g.speaker_uuid].append(g)
        # Only truly unassigned ambiguous cues appear in review queue; low-confidence cues are auto-accepted.
        if g.diarization_status == "ambiguous" and g.speaker_uuid is None and (g.translated_text or g.source_text):
            review_queue.append(
                {
                    "dubbing_segment_id": g.id,
                    "subtitle_segment_id": g.subtitle_segment_id,
                    "segment_index": g.segment_index,
                    "start_ms": g.start_ms,
                    "end_ms": g.end_ms,
                    "original_text": g.source_text,
                    "translated_text": g.translated_text,
                    "suggested_speaker_uuid": g.speaker_uuid,
                    "diarization_confidence": g.diarization_confidence,
                    "status": g.diarization_status,
                    "multi_speaker_overlap": bool(g.multi_speaker_overlap),
                }
            )

    speakers_payload: List[Dict[str, Any]] = []
    for sp in active_speakers:
        sp_turns = turns_by_uuid.get(sp.speaker_uuid, [])
        ranked_samples = sorted(
            sp_turns,
            key=lambda x: (1 if x.is_anchor else 0, 1 if 1.0 <= x.duration_seconds <= 7.0 else 0, x.confidence, x.duration_seconds),
            reverse=True,
        )[:6]
        sp_segs = segs_by_uuid.get(sp.speaker_uuid, [])
        if len(sp_segs) == 0:
            # Hide unused narrator or 0-sentence ghost/music speakers from the management panel.
            continue
        try:
            rec_reasons = json.loads(getattr(sp, "recommendation_reason_json", "[]") or "[]")
        except Exception:
            rec_reasons = []
        try:
            rec_alts = json.loads(getattr(sp, "recommendation_alternatives_json", "[]") or "[]")
        except Exception:
            rec_alts = []
        try:
            ac_prof = json.loads(getattr(sp, "acoustic_profile_json", "{}") or "{}")
        except Exception:
            ac_prof = {}
        speakers_payload.append(
            {
                "id": sp.id,
                "speaker_uuid": sp.speaker_uuid,
                "speaker_key": sp.speaker_key,
                "display_name": sp.display_name,
                "voice_id": sp.voice_id,
                "voice_locked": bool(getattr(sp, "voice_locked", False)),
                "recommended_voice_id": getattr(sp, "recommended_voice_id", None),
                "recommendation_confidence": getattr(sp, "recommendation_confidence", None),
                "recommendation_reason": rec_reasons if isinstance(rec_reasons, list) else [],
                "recommendation_alternatives": rec_alts if isinstance(rec_alts, list) else [],
                "acoustic_profile": ac_prof if isinstance(ac_prof, dict) else {},
                "provider_id": sp.provider_id,
                "default_style": sp.default_style,
                "speech_rate": sp.speech_rate,
                "volume": sp.volume,
                "status": sp.status,
                "confidence": sp.confidence,
                "turn_count": sp.turn_count or len(sp_turns),
                "segment_count": len(sp_segs),
                "total_speech_seconds": sp.total_speech_seconds or round(sum(t.duration_seconds for t in sp_turns), 2),
                "embedding_cohesion": sp.embedding_cohesion,
                "f0_median_hz": sp.f0_median_hz,
                "pitch_band": sp.pitch_band,
                "vocal_group": sp.vocal_group,
                "vocal_group_confidence": sp.vocal_group_confidence,
                "is_auto_detected": bool(sp.is_auto_detected),
                "sample_clips": [
                    {
                        "turn_id": t.id,
                        "start_time": t.start_time,
                        "end_time": t.end_time,
                        "duration_seconds": t.duration_seconds,
                        "confidence": t.confidence,
                        "is_anchor": bool(t.is_anchor),
                    }
                    for t in ranked_samples
                ],
            }
        )

    ambiguous_count = sum(1 for g in segs if g.diarization_status == "ambiguous" and g.speaker_uuid is None)
    needs_review_count = 0
    has_analysis = len(turns) > 0 or any(s.is_auto_detected for s in speakers_all)

    if not model_info["ready"]:
        ui_state = "model_error"
    elif latest_job and latest_job.state in {"PENDING", "RUNNING"}:
        ui_state = "analyzing"
    elif latest_job and latest_job.state == "FAILED" and not has_analysis:
        ui_state = "model_error"
    elif not has_analysis:
        ui_state = "not_analyzed"
    elif ambiguous_count > 0:
        ui_state = "partial_ambiguous"
    else:
        ui_state = "completed"

    audio_src = resolve_project_audio_source(db, dp.project_id)
    return {
        "project_id": dp.project_id,
        "dubbing_project_id": dp.id,
        "mode": dp.mode,
        "ui_state": ui_state,
        "models": model_info,
        "audio_source_available": audio_src is not None,
        "audio_source_kind": "vocals_stem" if (audio_src and audio_src.name == "vocals.wav") else ("original" if audio_src else "none"),
        "speakers": speakers_payload,
        "review_queue": review_queue,
        "counts": {
            "speakers": len(speakers_payload),
            "turns": len(turns),
            "segments_total": len(segs),
            "segments_assigned": sum(1 for g in segs if g.speaker_uuid is not None),
            "segments_ambiguous": ambiguous_count,
            "segments_needs_review": needs_review_count,
            "voice_overrides": sum(1 for g in segs if g.voice_override_id),
        },
        "corrections": [
            {
                "id": c.id,
                "operation_type": c.operation_type,
                "summary": c.summary,
                "is_undone": bool(c.is_undone),
                "created_at": c.created_at.isoformat() if c.created_at else None,
            }
            for c in corrections
        ],
        "can_undo": any(not c.is_undone for c in corrections),
        "latest_job": (
            {
                "id": latest_job.id,
                "state": latest_job.state,
                "progress_percent": latest_job.progress_percent,
                "current_step_message": latest_job.current_step_message,
                "error_message": latest_job.error_message,
                "metrics": json.loads(latest_job.metrics_json or "{}"),
                "started_at": latest_job.started_at.isoformat() if latest_job.started_at else None,
                "finished_at": latest_job.finished_at.isoformat() if latest_job.finished_at else None,
            }
            if latest_job
            else None
        ),
    }
