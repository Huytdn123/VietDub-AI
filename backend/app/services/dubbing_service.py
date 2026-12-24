"""Provider-agnostic Dubbing orchestration service (Local TTS only, zero Gemini TTS)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.media.dubbing_audio import measure_audio_info
from app.models import (
    DubbingJob,
    DubbingProject,
    DubbingSegment,
    DubbingSpeaker,
    MediaFile,
    Project,
    SubtitleSegment,
    SubtitleTrack,
    TTSVoice,
)
from app.providers.tts import DEFAULT_LOCAL_TTS_ENGINE, DEFAULT_LOCAL_TTS_PRECISION, get_tts_provider
from app.providers.tts.voice_registry import resolve_project_dubbing_paths
from app.security.validators import ValidationError, resolve_safe_path
from app.pipeline.text_filters import CREDIT_SKIP_REASON, is_credit_or_metadata_line
from app.services.prosody_service import parse_segment_prosody, prosody_cache_signature
from app.services.settings_service import get_app_config

DEFAULT_MIX_SETTINGS: Dict[str, Any] = {
    "source_mode": "vocal_removed_bg",
    "selected_audio_stream": 0,
    "tts_volume": 1.0,
    "bg_volume": 1.0,
    "sfx_volume": 1.0,
    "ducking_enabled": True,
    "ducking_db": -9.0,
    "ducking_attack_ms": 80,
    "ducking_release_ms": 220,
    "limiter_enabled": True,
    "expressive_mode": True,
}


def compute_tts_cache_key(
    *,
    text: str,
    provider_id: str,
    model_id: str,
    voice_id: str,
    language: str,
    style: str,
    speed: float,
    latent_sig: str = "",
    spoken_text: Optional[str] = None,
    prosody_sig: str = "",
) -> str:
    """
    Deterministic content-only hash.
    Intentionally excludes start_ms, end_ms, offset_ms, volume, and timeline position
    so moving/adjusting timestamps never invalidates cached TTS audio.
    """
    payload: Dict[str, Any] = {
        "v": 2,
        "text": text.strip(),
        "provider_id": provider_id.strip().lower(),
        "model_id": model_id.strip(),
        "voice_id": voice_id.strip(),
        "language": language.strip().lower(),
        "style": (style or "neutral").strip().lower(),
        "speed": round(float(speed or 1.0), 3),
        "latent_sig": latent_sig,
    }
    if spoken_text is not None and spoken_text.strip() and spoken_text.strip() != text.strip():
        payload["spoken_text"] = spoken_text.strip()
    if prosody_sig and prosody_sig != "flat_neutral_v1":
        payload["prosody_sig"] = prosody_sig
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _voice_latent_signature(db: Session, voice_id: str) -> str:
    row = db.scalar(select(TTSVoice).where(TTSVoice.voice_id == voice_id))
    if not row:
        return ""
    if row.latent_path and Path(row.latent_path).is_file():
        st = Path(row.latent_path).stat()
        return f"npz:{row.voice_id}:{st.st_size}:{int(st.st_mtime)}"
    if row.reference_audio_path and Path(row.reference_audio_path).is_file():
        st = Path(row.reference_audio_path).stat()
        return f"wav:{row.voice_id}:{st.st_size}:{int(st.st_mtime)}"
    return row.voice_id


def _normalize_local_provider(raw_provider: Optional[str], fallback_engine: str) -> str:
    val = (raw_provider or "").strip().lower()
    if val == "vieneu":
        return val
    return "vieneu"


def _normalize_model_id(provider_id: str, precision: str) -> str:
    prec = "fp32" if str(precision).lower() == "fp32" else DEFAULT_LOCAL_TTS_PRECISION
    return f"v3-turbo-{prec}"


def _default_voice_for_provider(provider_id: str) -> str:
    return "Hải Đăng"


_SYNC_FP_LOCK = __import__("threading").Lock()
_LAST_SYNC_FINGERPRINTS: Dict[str, tuple] = {}


def _compute_sync_fingerprint(db: Session, dp: DubbingProject) -> tuple:
    from sqlalchemy import func

    track_id = dp.track_id
    if not track_id:
        tr = db.scalar(select(SubtitleTrack.id).where(SubtitleTrack.project_id == dp.project_id, SubtitleTrack.is_active.is_(True)))
        if not tr:
            tr = db.scalar(select(SubtitleTrack.id).where(SubtitleTrack.project_id == dp.project_id))
        track_id = tr
    if track_id:
        seg_agg = db.execute(
            select(
                func.count(SubtitleSegment.id),
                func.max(SubtitleSegment.updated_at),
                func.coalesce(func.sum(func.length(SubtitleSegment.original_text) + func.length(SubtitleSegment.translated_text)), 0),
                func.coalesce(func.sum(SubtitleSegment.start_seconds + SubtitleSegment.end_seconds), 0.0),
            ).where(SubtitleSegment.track_id == track_id)
        ).one()
    else:
        seg_agg = (0, None, 0, 0.0)
    dub_cnt = db.scalar(select(func.count(DubbingSegment.id)).where(DubbingSegment.dubbing_project_id == dp.id)) or 0
    return (
        track_id,
        int(seg_agg[0] or 0),
        str(seg_agg[1] or ""),
        int(seg_agg[2] or 0),
        round(float(seg_agg[3] or 0.0), 3),
        int(dub_cnt),
        dp.mode,
        dp.provider,
        dp.model_id,
        dp.default_voice_id,
        dp.default_style,
        round(float(dp.default_speech_rate or 1.0), 3),
        dp.mix_settings_json,
    )


def ensure_dubbing_project(
    db: Session,
    project_id: str,
    *,
    track_id: Optional[str] = None,
    skip_sync_if_unchanged: bool = False,
) -> DubbingProject:
    project = db.get(Project, project_id)
    if not project:
        raise ValidationError("Không tìm thấy dự án.")

    app_cfg = get_app_config(db)
    local_cfg = app_cfg.get("local_tts") or {}
    default_eng = _normalize_local_provider(local_cfg.get("default_engine"), DEFAULT_LOCAL_TTS_ENGINE)
    default_prec = str(local_cfg.get("precision") or DEFAULT_LOCAL_TTS_PRECISION)
    default_model = _normalize_model_id(default_eng, default_prec)
    default_voice = _default_voice_for_provider(default_eng)

    dp = db.scalar(select(DubbingProject).where(DubbingProject.project_id == project_id))
    if dp is None:
        resolved_track = (
            db.get(SubtitleTrack, track_id)
            if track_id
            else db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id, SubtitleTrack.is_active.is_(True)))
        )
        if not resolved_track:
            resolved_track = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == project_id))

        media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
        mix_init = dict(DEFAULT_MIX_SETTINGS)
        if media and media.audio_tracks_json:
            try:
                atracks = json.loads(media.audio_tracks_json or "[]")
                if atracks and isinstance(atracks[0], dict) and "index" in atracks[0]:
                    mix_init["selected_audio_stream"] = int(atracks[0]["index"])
            except Exception:
                pass

        dp = DubbingProject(
            project_id=project_id,
            track_id=resolved_track.id if resolved_track else None,
            approval_mode="approved_only",
            mode="single_voice",
            provider=default_eng,
            model_id=default_model,
            language_code="vi-VN",
            default_voice_id=default_voice,
            default_style="neutral",
            default_speech_rate=1.0,
            status="DRAFT",
            mix_settings_json=json.dumps(mix_init, ensure_ascii=False),
            separation_mode="vocal_removed_bg",
            separation_quality_note=(
                "Mặc định tách giọng gốc (giảm kênh thoại trung tâm) và chỉ giữ nhạc nền + SFX kết hợp Dialogue Ducking."
            ),
        )
        db.add(dp)
        db.flush()
    else:
        # Ensure legacy Gemini/removed-engine configs normalize cleanly to VieNeu
        if dp.provider != "vieneu":
            dp.provider = default_eng
            dp.model_id = default_model
            dp.default_voice_id = default_voice
            dp.legacy_gemini_migrated = True
        if track_id and dp.track_id != track_id:
            dp.track_id = track_id

    if skip_sync_if_unchanged:
        fp = _compute_sync_fingerprint(db, dp)
        with _SYNC_FP_LOCK:
            if _LAST_SYNC_FINGERPRINTS.get(dp.id) == fp:
                return dp

    sync_subtitles_to_dubbing(db, dp)
    return dp


def sync_subtitles_to_dubbing(db: Session, dp: DubbingProject) -> List[DubbingSegment]:
    """
    Synchronize approved SubtitleSegments from the target SubtitleTrack into DubbingSegments.
    Strictly preserves translated_text verbatim, timestamp (unless edited), track_id, region_id, speaker_id.
    Never overwrites/invalidates cached audio if only timestamps or volume changed.
    """
    track = (
        db.get(SubtitleTrack, dp.track_id)
        if dp.track_id
        else db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == dp.project_id, SubtitleTrack.is_active.is_(True)))
    )
    if not track:
        track = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == dp.project_id))
    if not track:
        return []
    dp.track_id = track.id

    sub_segs = list(
        db.scalars(
            select(SubtitleSegment)
            .where(SubtitleSegment.track_id == track.id)
            .order_by(SubtitleSegment.segment_index)
        ).all()
    )

    # Ensure DubbingSpeakers exist for every distinct speaker_id (and default_speaker)
    all_sp_rows = list(
        db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id)).all()
    )
    speakers_by_key: Dict[str, DubbingSpeaker] = {
        sp.speaker_key: sp for sp in all_sp_rows if sp.status != "merged"
    }
    speakers_by_uuid: Dict[str, DubbingSpeaker] = {
        sp.speaker_uuid: sp for sp in all_sp_rows if sp.speaker_uuid
    }

    speaker_keys = ["default_speaker"]
    for s in sub_segs:
        sk = (s.speaker_id or "").strip()
        if sk and sk not in speaker_keys:
            speaker_keys.append(sk)

    for sk in speaker_keys:
        if sk not in speakers_by_key:
            sp = DubbingSpeaker(
                dubbing_project_id=dp.id,
                speaker_key=sk,
                display_name="Người nói mặc định" if sk == "default_speaker" else sk,
                provider_id=dp.provider,
                model_id=dp.model_id,
                voice_id=dp.default_voice_id,
                default_style=dp.default_style,
                speech_rate=dp.default_speech_rate,
                volume=1.0,
            )
            db.add(sp)
            db.flush()
            speakers_by_key[sk] = sp
            speakers_by_uuid[sp.speaker_uuid] = sp

    existing_by_sub_id: Dict[str, DubbingSegment] = {
        ds.subtitle_segment_id: ds
        for ds in db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)).all()
    }

    proj_paths = resolve_project_dubbing_paths(dp.project_id)
    cache_dir = proj_paths["cache"]
    is_single_voice = (dp.mode or "single_voice").strip().lower() == "single_voice"
    mix_cfg = dict(DEFAULT_MIX_SETTINGS)
    try:
        parsed_mix = json.loads(dp.mix_settings_json or "{}")
        if isinstance(parsed_mix, dict):
            mix_cfg.update(parsed_mix)
    except Exception:
        pass
    expressive_on = bool(mix_cfg.get("expressive_mode", True))

    synced_list: List[DubbingSegment] = []
    seen_sub_ids: set[str] = set()
    prev_spoken_norm = ""
    prev_spoken_end_ms = -99999
    for seg in sub_segs:
        seen_sub_ids.add(seg.id)
        sk = (seg.speaker_id or "").strip() or "default_speaker"
        ds = existing_by_sub_id.get(seg.id)
        sp = None
        if ds is not None and ds.speaker_uuid and ds.speaker_uuid in speakers_by_uuid:
            cand_sp = speakers_by_uuid[ds.speaker_uuid]
            if cand_sp.status == "merged" and cand_sp.merged_into_uuid in speakers_by_uuid:
                cand_sp = speakers_by_uuid[cand_sp.merged_into_uuid]
            sp = cand_sp
        if sp is None:
            sp = speakers_by_key.get(sk) or speakers_by_key.get("default_speaker")

        # Voice Priority: 1. segment voice_override_id -> 2. speaker voice_id -> 3. project default -> 'Hải Đăng'
        seg_override = (ds.voice_override_id or "").strip() if ds is not None else ""
        use_speaker_voice = (not is_single_voice) or (
            sp is not None and sp.is_auto_detected and ds is not None and ds.speaker_uuid is not None
        )
        eff_provider = dp.provider if not use_speaker_voice else (sp.provider_id if sp else dp.provider)
        eff_model_id = dp.model_id if not use_speaker_voice else (sp.model_id if sp else dp.model_id)
        if seg_override:
            eff_voice_id = seg_override
        elif use_speaker_voice and sp is not None and (sp.voice_id or "").strip():
            eff_voice_id = sp.voice_id.strip()
        elif (dp.default_voice_id or "").strip():
            eff_voice_id = dp.default_voice_id.strip()
        else:
            eff_voice_id = "Hải Đăng"
        eff_style = dp.default_style if not use_speaker_voice else (sp.default_style if sp else dp.default_style)
        eff_rate = dp.default_speech_rate if not use_speaker_voice else (sp.speech_rate if sp else dp.default_speech_rate)
        eff_vol = 1.0 if not use_speaker_voice else (sp.volume if sp else 1.0)

        start_ms = max(0, int(round(seg.start_seconds * 1000.0)))
        end_ms = max(start_ms + 100, int(round(seg.end_seconds * 1000.0)))
        text = seg.translated_text or ""
        cur_norm = "".join(ch for ch in text.lower() if ch.isalnum())
        is_consecutive_dup = (
            bool(cur_norm)
            and cur_norm == prev_spoken_norm
            and (start_ms - prev_spoken_end_ms) <= 1500
        )
        if cur_norm:
            prev_spoken_norm = cur_norm
            prev_spoken_end_ms = max(prev_spoken_end_ms, end_ms)

        is_credit = seg.review_status == "skipped_credit" or is_credit_or_metadata_line(seg.original_text, text)
        is_auto_skip = (not text.strip()) or is_consecutive_dup or is_credit
        skip_note = CREDIT_SKIP_REASON if is_credit else None

        seg_prosody = (
            parse_segment_prosody(ds.prosody_json, text)
            if (ds is not None and expressive_on and ds.prosody_json)
            else None
        )
        p_sig = prosody_cache_signature(seg_prosody, expressive_enabled=expressive_on) if seg_prosody else ""
        p_spoken = seg_prosody.get("spoken_text") if seg_prosody else None
        p_style = str(seg_prosody.get("style") or eff_style) if seg_prosody else eff_style

        latent_sig = _voice_latent_signature(db, eff_voice_id)
        ck = compute_tts_cache_key(
            text=text,
            provider_id=eff_provider,
            model_id=eff_model_id,
            voice_id=eff_voice_id,
            language=dp.language_code,
            style=p_style,
            speed=eff_rate,
            latent_sig=latent_sig,
            spoken_text=p_spoken,
            prosody_sig=p_sig,
        )
        cached_wav = cache_dir / f"{ck}.wav"

        if ds is None:
            has_cache = bool(text.strip()) and cached_wav.is_file()
            ds = DubbingSegment(
                dubbing_project_id=dp.id,
                subtitle_segment_id=seg.id,
                track_id=track.id,
                region_id=seg.region_id or "default",
                segment_index=seg.segment_index,
                source_text=seg.original_text or "",
                translated_text=text,
                review_status=seg.review_status or "pending",
                start_ms=start_ms,
                end_ms=end_ms,
                speaker_id=seg.speaker_id,
                voice_id=eff_voice_id,
                style=eff_style,
                provider=eff_provider,
                model_id=eff_model_id,
                cache_key=ck,
                audio_asset_path=str(cached_wav) if has_cache else None,
                playback_rate=eff_rate,
                volume=eff_vol,
                generation_status="SKIPPED" if is_auto_skip else ("CACHED" if has_cache else "PENDING"),
                sync_warning=skip_note,
            )
            db.add(ds)
        else:
            time_changed = (ds.start_ms != start_ms or ds.end_ms != end_ms)
            content_changed = (
                ds.translated_text != text
                or ds.provider != eff_provider
                or ds.model_id != eff_model_id
                or ds.voice_id != eff_voice_id
                or ds.style != eff_style
                or ds.cache_key != ck
            )
            # Purely cosmetic text tweaks (first-letter capitalization or trailing comma)
            # do not change spoken pronunciation; keep existing synced/cached audio valid.
            cosmetic_text_only = (
                ds.provider == eff_provider
                and ds.model_id == eff_model_id
                and ds.voice_id == eff_voice_id
                and ds.style == eff_style
                and (ds.translated_text or "").strip().rstrip(",，").lower()
                == text.strip().rstrip(",，").lower()
            )
            if content_changed and cosmetic_text_only and (
                (ds.synced_audio_path and Path(ds.synced_audio_path).is_file())
                or (ds.audio_asset_path and Path(ds.audio_asset_path).is_file())
            ):
                content_changed = False
            if ds.translated_text != text and ds.prosody_json and not cosmetic_text_only:
                # Subtitle wording changed: clear stale prosody so it re-analyzes cleanly
                ds.prosody_json = None
            ds.track_id = track.id
            ds.region_id = seg.region_id or "default"
            ds.segment_index = seg.segment_index
            ds.source_text = seg.original_text or ""
            ds.translated_text = text
            ds.review_status = seg.review_status or "pending"
            ds.start_ms = start_ms
            ds.end_ms = end_ms
            ds.speaker_id = seg.speaker_id
            ds.provider = eff_provider
            ds.model_id = eff_model_id
            ds.voice_id = eff_voice_id
            ds.style = eff_style
            ds.cache_key = ck

            if is_auto_skip:
                ds.generation_status = "SKIPPED"
                ds.sync_warning = skip_note or ds.sync_warning
                ds.error_message = None
            elif content_changed:
                if cached_wav.is_file():
                    ds.audio_asset_path = str(cached_wav)
                    ds.generation_status = "CACHED"
                    ds.error_message = None
                else:
                    ds.audio_asset_path = None
                    ds.synced_audio_path = None
                    ds.generation_status = "PENDING"
                    ds.error_message = None
            elif time_changed and ds.generation_status == "SYNCED":
                # Cache remains valid; only re-sync speed/window without regenerating TTS
                ds.generation_status = "CACHED" if (ds.audio_asset_path and Path(ds.audio_asset_path).is_file()) else "COMPLETED"
            elif ds.generation_status == "PENDING" and cached_wav.is_file():
                ds.audio_asset_path = str(cached_wav)
                ds.generation_status = "CACHED"

        synced_list.append(ds)

    for old_sub_id, old_ds in existing_by_sub_id.items():
        if old_sub_id not in seen_sub_ids:
            db.delete(old_ds)

    db.flush()
    try:
        fp = _compute_sync_fingerprint(db, dp)
        with _SYNC_FP_LOCK:
            _LAST_SYNC_FINGERPRINTS[dp.id] = fp
    except Exception:
        pass
    return synced_list


def update_speaker_mapping(
    db: Session,
    *,
    speaker_row_id: str,
    provider_id: Optional[str] = None,
    model_id: Optional[str] = None,
    voice_id: Optional[str] = None,
    style: Optional[str] = None,
    speech_rate: Optional[float] = None,
    volume: Optional[float] = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    sp = db.get(DubbingSpeaker, speaker_row_id)
    if not sp:
        raise ValidationError("Không tìm thấy nhân vật trong dự án lồng tiếng.")
    dp = db.get(DubbingProject, sp.dubbing_project_id)
    if not dp:
        raise ValidationError("Không tìm thấy cấu hình lồng tiếng của dự án.")

    prev_sig = (sp.provider_id, sp.voice_id)
    if provider_id is not None:
        prov_norm = _normalize_local_provider(provider_id, dp.provider)
        get_tts_provider(prov_norm)
        sp.provider_id = prov_norm
        if model_id is None:
            sp.model_id = _normalize_model_id(prov_norm, "int8")
        if voice_id is None and prov_norm != prev_sig[0]:
            sp.voice_id = _default_voice_for_provider(prov_norm)
    if model_id is not None:
        sp.model_id = model_id.strip() or sp.model_id
    if voice_id is not None:
        sp.voice_id = voice_id.strip() or sp.voice_id
    if style is not None:
        sp.default_style = style.strip() or "neutral"
    if speech_rate is not None:
        sp.speech_rate = max(0.75, min(1.5, float(speech_rate)))
    if volume is not None:
        sp.volume = max(0.0, min(2.0, float(volume)))
    if notes is not None:
        sp.notes = notes.strip() or None

    # Validate project isolation for cloned voices
    cloned_row = db.scalar(select(TTSVoice).where(TTSVoice.voice_id == sp.voice_id))
    if cloned_row:
        if cloned_row.project_id and cloned_row.project_id != dp.project_id and not cloned_row.allow_global_reuse:
            raise ValidationError("Giọng clone thuộc dự án khác và chưa được phép chia sẻ.")
        sp.reference_audio_path = cloned_row.reference_audio_path
    else:
        sp.reference_audio_path = None

    new_sig = (sp.provider_id, sp.voice_id)
    voice_changed = new_sig != prev_sig
    if voice_changed:
        # Count segments belonging to this speaker that already have generated audio
        segs = db.scalars(
            select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)
        ).all()
        matching_existing = [
            s
            for s in segs
            if ((s.speaker_id or "default_speaker") == sp.speaker_key)
            and s.generation_status in {"COMPLETED", "SYNCED", "CACHED"}
        ]
        if matching_existing:
            sp.voice_inconsistency_warning = (
                f"Đã đổi giọng từ {prev_sig[1]} ({prev_sig[0]}) sang {sp.voice_id} ({sp.provider_id}). "
                "Nên chạy 'Tạo lại toàn bộ track nhân vật' để giọng đồng nhất."
            )
        else:
            sp.voice_inconsistency_warning = None

    if voice_changed or speaker_row_id:
        total_speakers = db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id)).all()
        if len(total_speakers) > 1 or sp.speaker_key != "default_speaker":
            dp.mode = "multi_speaker"
    sync_subtitles_to_dubbing(db, dp)
    db.flush()
    return {
        "speaker": serialize_speaker(sp),
        "voice_changed": voice_changed,
        "warning": sp.voice_inconsistency_warning,
    }


def _curated_voice_catalog(provider_id: str) -> List[Dict[str, Any]]:
    return [
        {"voice_id": "Hải Đăng", "gender": "male", "accent": "Bắc", "style_tag": "tu_nhien"},
        {"voice_id": "Thiện Minh", "gender": "male", "accent": "Bắc", "style_tag": "doc_truyen"},
        {"voice_id": "Trúc Ly", "gender": "female", "accent": "Bắc", "style_tag": "tu_nhien"},
        {"voice_id": "Mai Anh", "gender": "female", "accent": "Bắc", "style_tag": "tin_tuc"},
        {"voice_id": "Quang Sơn", "gender": "male", "accent": "Trung", "style_tag": "tu_nhien"},
        {"voice_id": "Ngọc Trân", "gender": "female", "accent": "Trung", "style_tag": "tu_nhien"},
        {"voice_id": "Thái Sơn", "gender": "male", "accent": "Nam", "style_tag": "doc_truyen"},
        {"voice_id": "Minh Triết", "gender": "male", "accent": "Nam", "style_tag": "tin_tuc"},
        {"voice_id": "Thùy Dung", "gender": "female", "accent": "Nam", "style_tag": "tin_tuc"},
        {"voice_id": "Thục Đoan", "gender": "female", "accent": "Nam", "style_tag": "doc_truyen"},
    ]


def _infer_speaker_hints(
    speaker: DubbingSpeaker,
    char_meta_by_name: Dict[str, Dict[str, str]],
) -> Dict[str, Optional[str]]:
    text_blob = " ".join(
        [
            speaker.speaker_key or "",
            speaker.display_name or "",
            speaker.notes or "",
        ]
    ).lower()

    for cname, cinfo in char_meta_by_name.items():
        if cname and (cname in (speaker.speaker_key or "").lower() or cname in (speaker.display_name or "").lower()):
            text_blob += " " + " ".join(str(v) for v in cinfo.values()).lower()

    female_cues = ("nữ", "nu ", "female", "girl", "woman", "chị", "cô ", "em gái", "mẹ", "bà ", "nàng", "lady", "she/her", "she ")
    male_cues = ("nam", "male", "boy", "man", "anh ", "chú ", "ông ", "bố", "cha ", "chàng", "he/him", "he ")
    has_f = any(k in text_blob for k in female_cues)
    has_m = any(k in text_blob for k in male_cues)
    gender = "female" if (has_f and not has_m) else ("male" if (has_m and not has_f) else None)

    style: Optional[str] = None
    if any(k in text_blob for k in ("kể", "truyện", "narrator", "dẫn chuyện", "thuyết minh")):
        style = "doc_truyen"
    elif any(k in text_blob for k in ("tin tức", "news", "mc", "phát thanh")):
        style = "tin_tuc"

    return {"gender": gender, "style": style}


def auto_assign_speaker_voices(
    db: Session,
    project_id: str,
    *,
    provider_id: Optional[str] = None,
    preferred_accent: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Automatically assign distinct, role/gender-aware Local TTS preset voices to project speakers.
    Uses local voice metadata and project characters/speaker names only (zero cloud API calls).
    """
    dp = ensure_dubbing_project(db, project_id)
    target_provider = _normalize_local_provider(provider_id or dp.provider, DEFAULT_LOCAL_TTS_ENGINE)
    model_id = _normalize_model_id(target_provider, "fp32" if "fp32" in (dp.model_id or "") else DEFAULT_LOCAL_TTS_PRECISION)

    proj = db.get(Project, project_id)
    char_map: Dict[str, Dict[str, str]] = {}
    if proj and proj.characters_json:
        try:
            chars = json.loads(proj.characters_json or "[]")
            if isinstance(chars, list):
                for c in chars:
                    if isinstance(c, dict) and c.get("name"):
                        char_map[str(c["name"]).strip().lower()] = {str(k): str(v) for k, v in c.items() if v}
        except Exception:
            pass

    catalog = _curated_voice_catalog(target_provider)
    if preferred_accent and preferred_accent in {"Bắc", "Trung", "Nam"}:
        accent_matches = [v for v in catalog if v.get("accent") == preferred_accent]
        if accent_matches:
            catalog = accent_matches + [v for v in catalog if v not in accent_matches]

    speakers = list(
        db.scalars(
            select(DubbingSpeaker)
            .where(DubbingSpeaker.dubbing_project_id == dp.id)
            .order_by(DubbingSpeaker.speaker_key)
        ).all()
    )

    used_voices: set[str] = set()
    assignments: List[Dict[str, str]] = []

    for idx, sp in enumerate(speakers):
        hints = _infer_speaker_hints(sp, char_map)
        desired_gender = hints["gender"] or ("male" if idx % 2 == 0 else "female")
        desired_style = hints["style"]

        def _score(cand: Dict[str, Any]) -> tuple:
            in_use = 1 if cand["voice_id"] in used_voices else 0
            g_mismatch = 0 if cand.get("gender") == desired_gender else 1
            a_mismatch = 0 if (not preferred_accent or cand.get("accent") == preferred_accent) else 1
            s_mismatch = 0 if (not desired_style or cand.get("style_tag") == desired_style) else 1
            return (in_use, g_mismatch, a_mismatch, s_mismatch)

        ranked = sorted(catalog, key=_score)
        chosen = ranked[0]
        used_voices.add(chosen["voice_id"])

        prev_sig = (sp.provider_id, sp.voice_id)
        sp.provider_id = target_provider
        sp.model_id = model_id
        sp.voice_id = chosen["voice_id"]
        sp.reference_audio_path = None
        if prev_sig != (sp.provider_id, sp.voice_id):
            has_existing = bool(
                db.scalar(
                    select(DubbingSegment.id).where(
                        DubbingSegment.dubbing_project_id == dp.id,
                        DubbingSegment.generation_status.in_(["COMPLETED", "SYNCED", "CACHED"]),
                    )
                )
            )
            if has_existing:
                sp.voice_inconsistency_warning = (
                    f"Tự động đổi từ {prev_sig[1]} sang {sp.voice_id} — nên tạo lại track nhân vật để đồng nhất."
                )

        assignments.append(
            {
                "speaker_key": sp.speaker_key,
                "display_name": sp.display_name,
                "provider_id": sp.provider_id,
                "voice_id": sp.voice_id,
            }
        )

    if assignments:
        dp.provider = target_provider
        dp.model_id = model_id
        dp.default_voice_id = assignments[0]["voice_id"]
        if len(speakers) > 1:
            dp.mode = "multi_speaker"

    sync_subtitles_to_dubbing(db, dp)
    db.flush()
    return {
        "ok": True,
        "assignments": assignments,
        "state": build_dubbing_state_payload(db, dp),
    }


_AI_MAPPING_CACHE: Dict[str, Dict[str, Any]] = {}


def _diarize_project_subtitles_with_transcription(
    db: Session,
    project_id: str,
    dp: DubbingProject,
) -> Dict[str, Any]:
    """Use configured Gemini Transcription model to diarize multiple speakers from video audio."""
    from app.media.ffmpeg import extract_audio
    from app.providers.gemini_provider import GeminiTranscriptionProvider
    from app.security.secrets import get_gemini_api_key
    from app.services.settings_service import get_provider_config

    if not get_gemini_api_key():
        return {"diarized": False, "reason": "Chưa cấu hình Gemini API Key."}

    media = db.scalar(select(MediaFile).where(MediaFile.project_id == project_id))
    if not media or not media.has_audio or not media.stored_path or not Path(media.stored_path).is_file():
        return {"diarized": False, "reason": "Video không có track âm thanh để phân tách người nói."}

    track = db.get(SubtitleTrack, dp.track_id) if dp.track_id else None
    if not track:
        return {"diarized": False, "reason": "Không tìm thấy track phụ đề."}

    sub_segs = list(
        db.scalars(
            select(SubtitleSegment)
            .where(SubtitleSegment.track_id == track.id)
            .order_by(SubtitleSegment.segment_index)
        ).all()
    )
    if not sub_segs:
        return {"diarized": False, "reason": "Track phụ đề chưa có câu thoại."}

    provider_cfg = get_provider_config(db)
    asr_model = str(provider_cfg.get("gemini_transcription_model") or "gemini-3.5-transcribe")
    proj_paths = resolve_project_dubbing_paths(project_id)
    tmp_mp3 = proj_paths["root"] / "diarize_tmp.mp3"

    try:
        extract_audio(Path(media.stored_path), tmp_mp3)
        asr = GeminiTranscriptionProvider(model=asr_model)
        tx_res = asr.transcribe_audio(
            tmp_mp3,
            source_language="auto",
            enable_diarization=True,
        )
        cues = [c for c in (tx_res.segments or []) if (c.speaker_id or "").strip()]
        if not cues:
            return {"diarized": False, "reason": "Model Transcription không phát hiện nhiều người nói khác nhau."}

        distinct_speakers = {str(c.speaker_id).strip() for c in cues}
        if len(distinct_speakers) <= 1 and len(sub_segs) > 1:
            return {"diarized": False, "reason": f"Chỉ phát hiện 1 người nói ({next(iter(distinct_speakers))})."}

        import re

        def _tok_set(txt: str) -> set[str]:
            return {t for t in re.findall(r"[0-9a-zA-ZÀ-ỹ]+", (txt or "").lower()) if len(t) >= 2}

        matched = 0
        for seg in sub_segs:
            seg_toks = _tok_set(seg.original_text or "")
            best_spk = None
            best_score = -1.0
            for c in cues:
                # Consider cues within 3.5s edge distance
                edge_dist = max(0.0, c.start_seconds - seg.end_seconds, seg.start_seconds - c.end_seconds)
                if edge_dist > 3.5:
                    continue
                ov = max(0.0, min(seg.end_seconds, c.end_seconds) - max(seg.start_seconds, c.start_seconds))
                cue_toks = _tok_set(getattr(c, "text", "") or "")
                txt_bonus = 0.0
                if seg_toks and cue_toks:
                    txt_bonus = (len(seg_toks & cue_toks) / float(len(seg_toks))) * 5.0
                score = txt_bonus + ov - (edge_dist * 0.4)
                if score > best_score:
                    best_score = score
                    best_spk = str(c.speaker_id).strip()
            if best_spk:
                seg.speaker_id = best_spk
                matched += 1

        if matched > 0:
            db.flush()
            sync_subtitles_to_dubbing(db, dp)
        return {
            "diarized": len(distinct_speakers) > 1,
            "speakers_detected": sorted(distinct_speakers),
            "matched_segments": matched,
            "model": asr_model,
        }
    except Exception as exc:
        return {"diarized": False, "reason": f"Không thể tách giọng bằng {asr_model}: {exc}"}
    finally:
        tmp_mp3.unlink(missing_ok=True)


def _fallback_smart_mapping_from_library(
    speakers: List[DubbingSpeaker],
    usable_voices: List[Dict[str, Any]],
    char_map: Dict[str, Dict[str, str]],
) -> List[Dict[str, Any]]:
    used: set[str] = set()
    mappings: List[Dict[str, Any]] = []
    for idx, sp in enumerate(speakers):
        hints = _infer_speaker_hints(sp, char_map)
        desired_gender = hints["gender"] or ("male" if idx % 2 == 0 else "female")
        desired_style = hints["style"]

        def _score(v: Dict[str, Any]) -> tuple:
            in_use = 1 if v["voice_id"] in used else 0
            g_mis = 0 if str(v.get("gender") or "").lower() == desired_gender else 1
            s_mis = 0 if (not desired_style or desired_style in str(v.get("style") or "") or desired_style in str(v.get("description") or "")) else 1
            return (in_use, g_mis, s_mis)

        ranked = sorted(usable_voices, key=_score)
        chosen = ranked[0]
        is_dup = chosen["voice_id"] in used
        used.add(chosen["voice_id"])
        mappings.append(
            {
                "speaker_id": sp.speaker_key,
                "character_name": sp.display_name,
                "selected_voice_id": chosen["voice_id"],
                "selected_voice_name": chosen["voice_name"],
                "engine": chosen["engine"],
                "reason": (
                    f"Fallback cục bộ theo gợi ý ({desired_gender}"
                    + (", chia sẻ giọng do hết giọng trống" if is_dup else "")
                    + ")."
                ),
                "confidence": 0.65 if not is_dup else 0.45,
                "alternatives": [v["voice_id"] for v in ranked[1:3]],
                "needs_review": is_dup or hints["gender"] is None,
            }
        )
    return mappings


def ai_smart_map_speaker_voices(
    db: Session,
    project_id: str,
    *,
    separate_speakers: bool = True,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Use Gemini + live Voice Library (+ optional Transcription diarization) to recommend
    character-appropriate Local TTS voices without inventing voice IDs.
    """
    from pydantic import BaseModel, Field as PydanticField
    from app.providers.tts.voice_registry import get_voice_library_for_ai
    from app.providers.gemini_provider import _build_client, _with_backoff
    from app.security.secrets import get_gemini_api_key
    from app.services.settings_service import get_provider_config

    dp = ensure_dubbing_project(db, project_id)

    diarize_info: Optional[Dict[str, Any]] = None
    cur_speakers = list(
        db.scalars(
            select(DubbingSpeaker)
            .where(DubbingSpeaker.dubbing_project_id == dp.id)
            .order_by(DubbingSpeaker.speaker_key)
        ).all()
    )
    if separate_speakers and (len(cur_speakers) <= 1 and (not cur_speakers or cur_speakers[0].speaker_key == "default_speaker")):
        diarize_info = _diarize_project_subtitles_with_transcription(db, project_id, dp)
        cur_speakers = list(
            db.scalars(
                select(DubbingSpeaker)
                .where(DubbingSpeaker.dubbing_project_id == dp.id)
                .order_by(DubbingSpeaker.speaker_key)
            ).all()
        )

    all_library_voices = get_voice_library_for_ai(db, project_id)
    usable_voices = [v for v in all_library_voices if v.get("available_status")] or [
        v for v in all_library_voices if v.get("installed_status")
    ] or all_library_voices
    if not usable_voices:
        raise ValidationError("Voice Library hiện không có giọng khả dụng nào.")

    voice_by_id: Dict[str, Dict[str, Any]] = {str(v["voice_id"]): v for v in usable_voices}

    proj = db.get(Project, project_id)
    char_map: Dict[str, Dict[str, str]] = {}
    if proj and proj.characters_json:
        try:
            chars = json.loads(proj.characters_json or "[]")
            if isinstance(chars, list):
                for c in chars:
                    if isinstance(c, dict) and c.get("name"):
                        char_map[str(c["name"]).strip().lower()] = {str(k): str(v) for k, v in c.items() if v}
        except Exception:
            pass

    all_segs = list(
        db.scalars(
            select(DubbingSegment)
            .where(DubbingSegment.dubbing_project_id == dp.id)
            .order_by(DubbingSegment.segment_index)
        ).all()
    )
    speaker_profiles: List[Dict[str, Any]] = []
    for sp in cur_speakers:
        samples = [
            (s.translated_text or "").strip()
            for s in all_segs
            if ((s.speaker_id or "").strip() or "default_speaker") == sp.speaker_key and (s.translated_text or "").strip()
        ][:6]
        speaker_profiles.append(
            {
                "speaker_id": sp.speaker_key,
                "character_name": sp.display_name,
                "user_notes": sp.notes or "",
                "current_voice_id": sp.voice_id,
                "sample_lines": samples,
            }
        )

    provider_cfg = get_provider_config(db)
    model_name = str(provider_cfg.get("gemini_translation_model") or "gemini-4-helium")
    cache_payload = json.dumps(
        {
            "project_id": project_id,
            "track_id": dp.track_id,
            "speakers": speaker_profiles,
            "voices": usable_voices,
            "model": model_name,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()
    if not force_refresh and cache_key in _AI_MAPPING_CACHE:
        cached_res = dict(_AI_MAPPING_CACHE[cache_key])
        cached_res["cached"] = True
        cached_res["diarization"] = diarize_info
        cached_res["state"] = build_dubbing_state_payload(db, dp)
        return cached_res

    if not get_gemini_api_key():
        fb = _fallback_smart_mapping_from_library(cur_speakers, usable_voices, char_map)
        return {
            "ok": True,
            "source": "local_fallback",
            "warning": "Chưa cấu hình Gemini API Key — đã dùng thuật toán chọn giọng cục bộ từ Voice Library.",
            "diarization": diarize_info,
            "mappings": fb,
            "cached": False,
            "state": build_dubbing_state_payload(db, dp),
        }

    class _AIMappingItem(BaseModel):
        speaker_id: str
        character_name: str = ""
        selected_voice_id: str
        selected_voice_name: str = ""
        engine: str = "VieNeu-TTS"
        reason: str = ""
        confidence: float = PydanticField(default=0.8, ge=0.0, le=1.0)
        alternatives: List[str] = PydanticField(default_factory=list)
        needs_review: bool = False

    class _AIMappingResponse(BaseModel):
        mappings: List[_AIMappingItem]

    prompt_obj = {
        "task": "Phân tích đặc điểm từng nhân vật từ thoại & ghi chú và chọn voice_id phù hợp nhất từ danh sách voices thực tế.",
        "rules": [
            "CHỈ được chọn selected_voice_id có trong danh sách voices bên dưới. Tuyệt đối KHÔNG tự bịa voice_id.",
            "Ưu tiên: 1) Đúng giới tính giọng, 2) Ngôn ngữ, 3) Vùng miền, 4) Độ tuổi giọng, 5) Chất giọng (trầm/trung/cao), 6) Phong cách & cảm xúc.",
            "Mặc định mỗi nhân vật một giọng khác nhau (không gán trùng voice_id nếu vẫn còn giọng phù hợp).",
            "Không suy đoán danh tính thật ngoài đời của người nói.",
        ],
        "characters_metadata": list(char_map.values()),
        "speakers": speaker_profiles,
        "voices": usable_voices,
    }

    parsed_items: List[Dict[str, Any]] = []
    source = "gemini_ai"
    warning_msg: Optional[str] = None

    try:
        client = _build_client()
        raw_text = ""
        last_err: Optional[Exception] = None
        for attempt in range(2):
            try:
                def _call():
                    return client.models.generate_content(
                        model=model_name,
                        contents=json.dumps(prompt_obj, ensure_ascii=False),
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": _AIMappingResponse,
                            "temperature": 0.2,
                        },
                    )
                resp = _with_backoff(_call, max_attempts=2, base_delay=1.5)
                raw_text = (getattr(resp, "text", None) or "").strip()
                data = _AIMappingResponse.model_validate_json(raw_text)
                parsed_items = [item.model_dump() for item in data.mappings]
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
    except Exception as exc:
        source = "local_fallback"
        warning_msg = f"Gemini không khả dụng ({exc}) — đã dùng gợi ý cục bộ từ Voice Library."
        parsed_items = _fallback_smart_mapping_from_library(cur_speakers, usable_voices, char_map)

    # Strict post-validation & anti-duplicate guard
    by_spk = {str(item.get("speaker_id")): item for item in parsed_items}
    used_voice_ids: set[str] = set()
    validated_mappings: List[Dict[str, Any]] = []

    for idx, sp in enumerate(cur_speakers):
        raw = dict(by_spk.get(sp.speaker_key) or {})
        cand_id = str(raw.get("selected_voice_id") or "").strip()
        needs_review = bool(raw.get("needs_review", False))
        reason = str(raw.get("reason") or "").strip()

        if cand_id not in voice_by_id:
            # Invalid or missing voice_id -> pick closest unused from library
            unused = [v for v in usable_voices if v["voice_id"] not in used_voice_ids] or usable_voices
            cand_id = unused[0]["voice_id"]
            needs_review = True
            reason = f"[Đã hiệu chỉnh về giọng có sẵn] {reason}".strip()

        if cand_id in used_voice_ids:
            unused = [v for v in usable_voices if v["voice_id"] not in used_voice_ids]
            if unused:
                # Re-pick closest unused voice to avoid duplicate speaker voices
                target_gender = str(voice_by_id[cand_id].get("gender") or "")
                unused_same_g = [v for v in unused if str(v.get("gender") or "") == target_gender]
                replacement = unused_same_g[0] if unused_same_g else unused[0]
                cand_id = replacement["voice_id"]
                reason = f"{reason} (Đổi sang giọng riêng để tránh trùng nhân vật)".strip()
            else:
                needs_review = True
                reason = f"{reason} (Cảnh báo: dùng chung giọng do số nhân vật vượt quá số giọng khả dụng)".strip()

        used_voice_ids.add(cand_id)
        vmeta = voice_by_id[cand_id]
        alts = [a for a in (raw.get("alternatives") or []) if str(a) in voice_by_id and str(a) != cand_id]
        validated_mappings.append(
            {
                "speaker_id": sp.speaker_key,
                "character_name": str(raw.get("character_name") or sp.display_name),
                "selected_voice_id": cand_id,
                "selected_voice_name": str(vmeta.get("voice_name") or cand_id),
                "engine": str(vmeta.get("engine") or "VieNeu-TTS"),
                "reason": reason or "Phù hợp đặc điểm nhân vật và ngữ cảnh hội thoại.",
                "confidence": round(float(raw.get("confidence") or 0.85), 2),
                "alternatives": alts[:3],
                "needs_review": needs_review,
            }
        )

    result = {
        "ok": True,
        "source": source,
        "model": model_name,
        "warning": warning_msg,
        "diarization": diarize_info,
        "mappings": validated_mappings,
        "cached": False,
        "state": build_dubbing_state_payload(db, dp),
    }
    if source == "gemini_ai":
        _AI_MAPPING_CACHE[cache_key] = dict(result)
    return result


def apply_ai_smart_mappings(
    db: Session,
    project_id: str,
    mappings: List[Dict[str, Any]],
    *,
    overwrite_manual: bool = False,
) -> Dict[str, Any]:
    """Apply validated AI speaker-to-voice mappings without overwriting manual user edits unless requested."""
    from app.providers.tts.voice_registry import get_voice_library_for_ai

    dp = ensure_dubbing_project(db, project_id)
    valid_voices = {str(v["voice_id"]): v for v in get_voice_library_for_ai(db, project_id)}
    speakers_by_key = {
        sp.speaker_key: sp
        for sp in db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id)).all()
    }

    applied: List[str] = []
    skipped_manual: List[str] = []
    for m in mappings:
        spk_key = str(m.get("speaker_id") or "").strip()
        vid = str(m.get("selected_voice_id") or "").strip()
        sp = speakers_by_key.get(spk_key)
        if not sp or vid not in valid_voices:
            continue
        is_manual = bool(sp.voice_id and dp.default_voice_id and sp.voice_id != dp.default_voice_id and sp.voice_id != vid)
        if is_manual and not overwrite_manual:
            skipped_manual.append(spk_key)
            continue
        vmeta = valid_voices[vid]
        sp.provider_id = str(vmeta.get("provider_id") or "vieneu")
        sp.voice_id = vid
        sp.reference_audio_path = None
        applied.append(spk_key)

    if len(speakers_by_key) > 1:
        dp.mode = "multi_speaker"
    sync_subtitles_to_dubbing(db, dp)
    db.flush()
    return {
        "ok": True,
        "applied_speakers": applied,
        "skipped_manual_speakers": skipped_manual,
        "state": build_dubbing_state_payload(db, dp),
    }


def deduplicate_consecutive_subtitles(db: Session, track_id: str) -> Dict[str, Any]:
    """Merge duplicate consecutive subtitle cues across region bounces while extending end_seconds so no subtitle is lost."""
    import difflib
    from app.media.ocr import _is_same_or_partial_cue, _pick_cleaner_cue_text

    segs = list(
        db.scalars(
            select(SubtitleSegment)
            .where(SubtitleSegment.track_id == track_id)
            .order_by(SubtitleSegment.start_seconds, SubtitleSegment.segment_index)
        ).all()
    )
    if len(segs) <= 1:
        return {"merged_count": 0, "remaining_count": len(segs)}

    kept: List[SubtitleSegment] = []
    removed_ids: List[str] = []

    for cur in segs:
        if not kept:
            kept.append(cur)
            continue
        prev = kept[-1]
        gap = float(cur.start_seconds) - float(prev.end_seconds)
        same_orig = _is_same_or_partial_cue(prev.original_text or "", cur.original_text or "", had_gap=(gap > 0.2))
        pt = "".join(ch for ch in (prev.translated_text or "").lower() if ch.isalnum())
        ct = "".join(ch for ch in (cur.translated_text or "").lower() if ch.isalnum())
        same_trans = bool(pt and ct and (pt == ct or difflib.SequenceMatcher(None, pt, ct).ratio() >= 0.88))

        if gap <= 1.2 and (same_orig or same_trans):
            # Extend display window so merged subtitle stays visible without interruption
            prev.end_seconds = round(max(float(prev.end_seconds), float(cur.end_seconds)), 3)
            prev.original_text = _pick_cleaner_cue_text(prev.original_text or "", cur.original_text or "")
            if (not (prev.translated_text or "").strip()) and (cur.translated_text or "").strip():
                prev.translated_text = cur.translated_text
            if prev.region_id != cur.region_id and cur.region_id == "bottom":
                prev.region_id = "bottom"
            removed_ids.append(cur.id)
        else:
            kept.append(cur)

    if removed_ids:
        from sqlalchemy import delete as sa_delete
        db.execute(sa_delete(SubtitleSegment).where(SubtitleSegment.id.in_(removed_ids)))
        db.flush()
        for idx, s in enumerate(kept, start=1):
            s.segment_index = idx
        db.flush()

    return {"merged_count": len(removed_ids), "remaining_count": len(kept)}


def get_project_cache_stats(project_id: str) -> Dict[str, Any]:
    proj_paths = resolve_project_dubbing_paths(project_id)
    cache_dir = proj_paths["cache"]
    files = [f for f in cache_dir.iterdir() if f.is_file() and f.suffix.lower() == ".wav"]
    total_bytes = sum(f.stat().st_size for f in files)
    return {
        "project_id": project_id,
        "cache_dir": str(cache_dir),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }


def clear_project_cache(db: Session, project_id: str) -> Dict[str, Any]:
    proj_paths = resolve_project_dubbing_paths(project_id)
    cache_dir = proj_paths["cache"].resolve()
    removed = 0
    freed = 0
    for f in cache_dir.iterdir():
        if not f.is_file():
            continue
        resolved = f.resolve()
        if not resolved.is_relative_to(cache_dir):
            continue
        sz = resolved.stat().st_size
        try:
            resolved.unlink(missing_ok=True)
            removed += 1
            freed += sz
        except OSError:
            pass

    dp = db.scalar(select(DubbingProject).where(DubbingProject.project_id == project_id))
    if dp:
        from app.models import DubbingSegmentState
        segs = db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)).all()
        for seg in segs:
            seg.audio_asset_path = None
            seg.synced_audio_path = None
            if seg.generation_status in {"CACHED", "COMPLETED", "SYNCED"}:
                seg.generation_status = "PENDING"
        seg_states = db.scalars(
            select(DubbingSegmentState).where(DubbingSegmentState.dubbing_project_id == dp.id)
        ).all()
        for st in seg_states:
            st.audio_asset_path = None
            if st.generation_status == "CACHED":
                st.generation_status = "PENDING"
        db.flush()

    return {
        "cleared": True,
        "removed_files": removed,
        "freed_bytes": freed,
        "freed_mb": round(freed / (1024 * 1024), 2),
    }


def serialize_speaker(sp: DubbingSpeaker) -> Dict[str, Any]:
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
    return {
        "id": sp.id,
        "speaker_uuid": sp.speaker_uuid,
        "dubbing_project_id": sp.dubbing_project_id,
        "speaker_key": sp.speaker_key,
        "display_name": sp.display_name,
        "provider_id": sp.provider_id,
        "model_id": sp.model_id,
        "voice_id": sp.voice_id,
        "voice_locked": bool(getattr(sp, "voice_locked", False)),
        "recommended_voice_id": getattr(sp, "recommended_voice_id", None),
        "recommendation_confidence": getattr(sp, "recommendation_confidence", None),
        "recommendation_reason": rec_reasons if isinstance(rec_reasons, list) else [],
        "recommendation_alternatives": rec_alts if isinstance(rec_alts, list) else [],
        "acoustic_profile": ac_prof if isinstance(ac_prof, dict) else {},
        "reference_audio_path": sp.reference_audio_path,
        "voice_inconsistency_warning": sp.voice_inconsistency_warning,
        "default_style": sp.default_style,
        "speech_rate": sp.speech_rate,
        "volume": sp.volume,
        "status": sp.status,
        "confidence": sp.confidence,
        "turn_count": sp.turn_count,
        "total_speech_seconds": sp.total_speech_seconds,
        "embedding_cohesion": sp.embedding_cohesion,
        "f0_median_hz": sp.f0_median_hz,
        "pitch_band": sp.pitch_band,
        "vocal_group": sp.vocal_group,
        "vocal_group_confidence": sp.vocal_group_confidence,
        "is_auto_detected": bool(sp.is_auto_detected),
        "merged_into_uuid": sp.merged_into_uuid,
        "notes": sp.notes,
    }


def serialize_dubbing_segment(
    seg: DubbingSegment,
    *,
    mode_state: Optional[Any] = None,
    mode: Optional[str] = None,
    speaker_voice_id: Optional[str] = None,
) -> Dict[str, Any]:
    if mode_state is not None:
        eff_voice_id = mode_state.voice_id
        eff_style = mode_state.style
        eff_provider = mode_state.provider
        eff_model_id = mode_state.model_id
        eff_cache_key = mode_state.cache_key
        eff_asset = mode_state.audio_asset_path
        eff_synced = mode_state.synced_audio_path
        eff_dur_ms = mode_state.audio_duration_ms
        eff_start = mode_state.effective_start_ms
        eff_end = mode_state.effective_end_ms
        eff_rate = mode_state.playback_rate
        eff_vol = mode_state.volume
        eff_offset = mode_state.offset_ms
        eff_status = mode_state.generation_status
        eff_warn = mode_state.sync_warning
        eff_err = mode_state.error_message
        eff_rate_locked = mode_state.rate_locked
        eff_mode = mode_state.mode
    else:
        eff_voice_id = seg.voice_id
        eff_style = seg.style
        eff_provider = seg.provider
        eff_model_id = seg.model_id
        eff_cache_key = seg.cache_key
        eff_asset = seg.audio_asset_path
        eff_synced = seg.synced_audio_path
        eff_dur_ms = seg.audio_duration_ms
        eff_start = seg.effective_start_ms
        eff_end = seg.effective_end_ms
        eff_rate = seg.playback_rate
        eff_vol = seg.volume
        eff_offset = seg.offset_ms
        eff_status = seg.generation_status
        eff_warn = seg.sync_warning
        eff_err = seg.error_message
        eff_rate_locked = seg.rate_locked
        eff_mode = mode or "single_voice"

    has_audio = bool(
        (eff_synced and Path(eff_synced).is_file())
        or (eff_asset and Path(eff_asset).is_file())
    )
    if eff_mode == "single_voice":
        voice_source = "project_default"
    else:
        voice_source = "segment_override" if seg.voice_override_id else ("speaker_default" if seg.speaker_uuid else "project_default")
    return {
        "id": seg.id,
        "dubbing_project_id": seg.dubbing_project_id,
        "subtitle_segment_id": seg.subtitle_segment_id,
        "track_id": seg.track_id,
        "region_id": seg.region_id,
        "segment_index": seg.segment_index,
        "source_text": seg.source_text,
        "translated_text": seg.translated_text,
        "review_status": seg.review_status,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
        "speaker_id": seg.speaker_id,
        "speaker_uuid": seg.speaker_uuid,
        "speaker_voice_id": speaker_voice_id or (eff_voice_id if not seg.voice_override_id else None),
        "mode": eff_mode,
        "voice_id": eff_voice_id,
        "voice_override_id": seg.voice_override_id,
        "voice_source": voice_source,
        "diarization_confidence": seg.diarization_confidence,
        "diarization_status": seg.diarization_status,
        "multi_speaker_overlap": bool(seg.multi_speaker_overlap),
        "style": eff_style,
        "provider": eff_provider,
        "model_id": eff_model_id,
        "cache_key": eff_cache_key,
        "audio_asset_path": eff_asset,
        "synced_audio_path": eff_synced,
        "audio_duration_ms": eff_dur_ms,
        "effective_start_ms": eff_start,
        "effective_end_ms": eff_end,
        "playback_rate": eff_rate,
        "volume": eff_vol,
        "offset_ms": eff_offset,
        "generation_status": eff_status,
        "sync_warning": eff_warn,
        "error_message": eff_err,
        "rate_locked": eff_rate_locked,
        "has_audio": has_audio,
        "prosody": parse_segment_prosody(seg.prosody_json, seg.translated_text),
    }


def serialize_dubbing_job(job: DubbingJob) -> Dict[str, Any]:
    job_mode: Optional[str] = None
    try:
        opts = json.loads(job.options_json or "{}")
        if isinstance(opts, dict) and opts.get("mode") in {"single_voice", "multi_speaker"}:
            job_mode = str(opts["mode"])
    except Exception:
        pass
    return {
        "id": job.id,
        "dubbing_project_id": job.dubbing_project_id,
        "project_id": job.project_id,
        "job_type": job.job_type,
        "mode": job_mode,
        "state": job.state,
        "progress_percent": job.progress_percent,
        "current_step_message": job.current_step_message,
        "total_items": job.total_items,
        "completed_items": job.completed_items,
        "failed_items": job.failed_items,
        "error_message": job.error_message,
        "output_path": job.output_path,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
    }


def build_dubbing_state_payload(
    db: Session,
    dp: DubbingProject,
    *,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    from app.services.dubbing_mode_service import (
        compute_mode_counts,
        ensure_mode_segment_states,
        get_mode_mixed_path,
        normalize_mode,
        summarize_mode_state,
    )

    active_mode = normalize_mode(mode, dp.mode)
    speakers = list(
        db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id).order_by(DubbingSpeaker.speaker_key)).all()
    )
    segments = list(
        db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id).order_by(DubbingSegment.segment_index)).all()
    )
    latest_job = db.scalar(
        select(DubbingJob).where(DubbingJob.dubbing_project_id == dp.id).order_by(DubbingJob.created_at.desc())
    )
    mix_settings = dict(DEFAULT_MIX_SETTINGS)
    try:
        parsed_mix = json.loads(dp.mix_settings_json or "{}")
        if isinstance(parsed_mix, dict):
            mix_settings.update(parsed_mix)
    except Exception:
        pass
    expressive_on = bool(mix_settings.get("expressive_mode", True))

    mode_states_map = ensure_mode_segment_states(
        db,
        dp,
        active_mode,
        compute_cache_key_fn=compute_tts_cache_key,
        voice_latent_sig_fn=_voice_latent_signature,
        parse_prosody_fn=parse_segment_prosody,
        prosody_sig_fn=prosody_cache_signature,
        expressive_enabled=expressive_on,
    )
    mode_states_list = [mode_states_map[s.subtitle_segment_id] for s in segments if s.subtitle_segment_id in mode_states_map]
    counts = compute_mode_counts(mode_states_list)

    active_mixed_p = get_mode_mixed_path(dp, active_mode)
    has_real_dub_audio = counts["completed"] > 0 or any(
        st.generation_status in {"COMPLETED", "SYNCED", "CACHED"}
        and (
            (st.synced_audio_path and Path(st.synced_audio_path).is_file())
            or (st.audio_asset_path and Path(st.audio_asset_path).is_file())
        )
        for st in mode_states_list
    )

    mode_summaries = {
        "single_voice": summarize_mode_state(db, dp, "single_voice"),
        "multi_speaker": summarize_mode_state(db, dp, "multi_speaker"),
    }

    speakers_by_uuid = {sp.speaker_uuid: sp for sp in speakers if sp.speaker_uuid}
    return {
        "dubbing_project": {
            "id": dp.id,
            "project_id": dp.project_id,
            "track_id": dp.track_id,
            "approval_mode": dp.approval_mode,
            "mode": active_mode,
            "persisted_mode": dp.mode,
            "provider": dp.provider,
            "model_id": dp.model_id,
            "language_code": dp.language_code,
            "default_voice_id": dp.default_voice_id,
            "default_style": dp.default_style,
            "default_speech_rate": dp.default_speech_rate,
            "status": dp.status,
            "mix_settings": mix_settings,
            "separation_mode": dp.separation_mode,
            "separation_quality_note": dp.separation_quality_note,
            "separated_stems_available": bool(dp.separated_bg_path and Path(dp.separated_bg_path).is_file()),
            "expressive_mode": expressive_on,
            "mixed_audio_path": str(active_mixed_p) if active_mixed_p else None,
            "mixed_audio_mtime": int(active_mixed_p.stat().st_mtime * 1000) if (active_mixed_p and active_mixed_p.is_file()) else 0,
            "mixed_audio_available": bool(has_real_dub_audio and active_mixed_p and active_mixed_p.is_file()),
            "mixed_single_audio_available": bool(mode_summaries["single_voice"]["mixed_audio_available"]),
            "mixed_multi_audio_available": bool(mode_summaries["multi_speaker"]["mixed_audio_available"]),
            "legacy_gemini_migrated": bool(dp.legacy_gemini_migrated),
        },
        "active_mode": active_mode,
        "mode_summaries": mode_summaries,
        "speakers": [serialize_speaker(sp) for sp in speakers],
        "segments": [
            serialize_dubbing_segment(
                seg,
                mode_state=mode_states_map.get(seg.subtitle_segment_id),
                mode=active_mode,
                speaker_voice_id=(speakers_by_uuid[seg.speaker_uuid].voice_id if seg.speaker_uuid in speakers_by_uuid else None),
            )
            for seg in segments
        ],
        "counts": counts,
        "latest_job": serialize_dubbing_job(latest_job) if latest_job else None,
        "cache_stats": get_project_cache_stats(dp.project_id),
    }
