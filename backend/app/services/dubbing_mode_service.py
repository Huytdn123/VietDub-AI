"""Per-mode isolation helpers for single_voice vs multi_speaker dubbing.

Shared across modes (never duplicated):
- Source video/audio
- Separated stems/ (vocals.wav, instrumental.wav)
- Subtitle original & translated text
- TTS cache/ (<cache_key>.wav keyed by text + voice + provider/model + style + prosody + speed + latent_sig)

Strictly isolated per mode:
- DubbingSegmentState DB rows keyed by (dubbing_project_id, subtitle_segment_id, mode)
- segments/single/synced_<seg_id>.wav vs segments/multi/synced_<seg_id>.wav
- exports/mixed_single.m4a vs exports/mixed_multi.m4a
- Mode-level progress counts, error status, and updated_at timestamps
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

_STATE_SYNC_LOCK = threading.Lock()

from app.models import (
    DubbingProject,
    DubbingSegment,
    DubbingSegmentState,
    DubbingSpeaker,
    Project,
)
from app.pipeline.text_filters import CREDIT_SKIP_REASON, is_credit_or_metadata_line
from app.providers.tts.voice_registry import resolve_project_dubbing_paths
from app.security.validators import resolve_safe_path

VALID_MODES: Tuple[str, str] = ("single_voice", "multi_speaker")
MODE_DIR_NAMES: Dict[str, str] = {
    "single_voice": "single",
    "multi_speaker": "multi",
}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def normalize_mode(raw: Optional[str], fallback: str = "single_voice") -> str:
    val = (raw or "").strip().lower()
    if val in VALID_MODES:
        return val
    fb = (fallback or "").strip().lower()
    return fb if fb in VALID_MODES else "single_voice"


def resolve_mode_paths(project_id: str, mode: str) -> Dict[str, Path]:
    """Return isolated segment/export dirs plus shared cache/stems for a given mode."""
    norm = normalize_mode(mode)
    base = resolve_project_dubbing_paths(project_id)
    sub_name = MODE_DIR_NAMES[norm]
    seg_mode_dir = resolve_safe_path(base["segments"], sub_name)
    seg_mode_dir.mkdir(parents=True, exist_ok=True)
    mixed_filename = "mixed_single.m4a" if norm == "single_voice" else "mixed_multi.m4a"
    dialogue_filename = "dialogue_single.wav" if norm == "single_voice" else "dialogue_multi.wav"
    return {
        "root": base["root"],
        "segments": seg_mode_dir,
        "legacy_segments": base["segments"],
        "cache": base["cache"],
        "stems": base["stems"],
        "exports": base["exports"],
        "voices": base["voices"],
        "previews": base["previews"],
        "mixed_m4a": resolve_safe_path(base["exports"], mixed_filename),
        "dialogue_wav": resolve_safe_path(base["exports"], dialogue_filename),
    }


def get_mode_mixed_path(dp: DubbingProject, mode: str) -> Optional[Path]:
    """Strictly return the requested mode's mixed audio path. Never falls back to the other mode."""
    norm = normalize_mode(mode, dp.mode)
    raw = dp.mixed_single_audio_path if norm == "single_voice" else dp.mixed_multi_audio_path
    if raw:
        p = Path(raw)
        if p.is_file():
            return p
    # Check canonical per-mode file path in case it exists on disk without DB pointer
    mode_paths = resolve_mode_paths(dp.project_id, norm)
    if mode_paths["mixed_m4a"].is_file():
        return mode_paths["mixed_m4a"]
    return None


def set_mode_mixed_path(dp: DubbingProject, mode: str, path: Path) -> None:
    """Persist mixed audio path & timestamp ONLY for the specified mode."""
    norm = normalize_mode(mode, dp.mode)
    now = utcnow()
    if norm == "single_voice":
        dp.mixed_single_audio_path = str(path)
        dp.single_updated_at = now
    else:
        dp.mixed_multi_audio_path = str(path)
        dp.multi_updated_at = now
    # Keep legacy mixed_audio_path aligned with the currently active mode only
    if normalize_mode(dp.mode) == norm:
        dp.mixed_audio_path = str(path)


def get_mode_updated_at(dp: DubbingProject, mode: str) -> Optional[str]:
    norm = normalize_mode(mode, dp.mode)
    dt = dp.single_updated_at if norm == "single_voice" else dp.multi_updated_at
    return dt.isoformat() if dt else None


def resolve_segment_target_voice(
    seg: DubbingSegment,
    speakers_by_uuid: Dict[str, DubbingSpeaker],
    dp: DubbingProject,
    mode: str,
) -> Dict[str, Any]:
    """Compute effective provider/model/voice/style/rate/volume/source for a segment in a given mode.

    single_voice: always uses project default voice (so single & multi stay genuinely distinct).
    multi_speaker: 1. sentence voice_override_id -> 2. speaker voice_id -> 3. project default -> 'Hải Đăng'.
    """
    norm = normalize_mode(mode, dp.mode)
    proj_default = (dp.default_voice_id or "").strip() or "Hải Đăng"

    if norm == "single_voice":
        return {
            "provider": dp.provider or "vieneu",
            "model_id": dp.model_id or "v3-turbo-int8",
            "voice_id": proj_default,
            "style": dp.default_style or "neutral",
            "speech_rate": float(dp.default_speech_rate or 1.0),
            "volume": 1.0,
            "voice_source": "project_default",
        }

    # multi_speaker mode
    sp: Optional[DubbingSpeaker] = None
    if seg.speaker_uuid and seg.speaker_uuid in speakers_by_uuid:
        cand = speakers_by_uuid[seg.speaker_uuid]
        if cand.status == "merged" and cand.merged_into_uuid in speakers_by_uuid:
            cand = speakers_by_uuid[cand.merged_into_uuid]
        sp = cand

    override_id = (seg.voice_override_id or "").strip()
    if override_id:
        return {
            "provider": (sp.provider_id if sp else dp.provider) or "vieneu",
            "model_id": (sp.model_id if sp else dp.model_id) or "v3-turbo-int8",
            "voice_id": override_id,
            "style": (sp.default_style if sp else dp.default_style) or "neutral",
            "speech_rate": float((sp.speech_rate if sp else dp.default_speech_rate) or 1.0),
            "volume": float((sp.volume if sp else 1.0) or 1.0),
            "voice_source": "segment_override",
        }
    if sp is not None and (sp.voice_id or "").strip():
        return {
            "provider": sp.provider_id or dp.provider or "vieneu",
            "model_id": sp.model_id or dp.model_id or "v3-turbo-int8",
            "voice_id": sp.voice_id.strip(),
            "style": sp.default_style or dp.default_style or "neutral",
            "speech_rate": float(sp.speech_rate or dp.default_speech_rate or 1.0),
            "volume": float(sp.volume or 1.0),
            "voice_source": "speaker_default",
        }
    return {
        "provider": dp.provider or "vieneu",
        "model_id": dp.model_id or "v3-turbo-int8",
        "voice_id": proj_default,
        "style": dp.default_style or "neutral",
        "speech_rate": float(dp.default_speech_rate or 1.0),
        "volume": 1.0,
        "voice_source": "project_default",
    }


def _file_exists(raw_path: Optional[str]) -> bool:
    return bool(raw_path and Path(raw_path).is_file())


def ensure_mode_segment_states(
    db: Session,
    dp: DubbingProject,
    mode: str,
    *,
    compute_cache_key_fn: Callable[..., str],
    voice_latent_sig_fn: Callable[[Session, str], str],
    parse_prosody_fn: Callable[[Optional[str], str], Dict[str, Any]],
    prosody_sig_fn: Callable[..., str],
    expressive_enabled: bool = True,
) -> Dict[str, DubbingSegmentState]:
    """Ensure DubbingSegmentState rows exist and match current text/voice config for `mode` ONLY.

    Thread-safe against concurrent GET /dubbing polls and background worker runs.
    Never copies single_voice SYNCED status or synced_audio_path into multi_speaker.
    A multi_speaker segment can become CACHED only when its exact shared cache/<cache_key>.wav exists.
    """
    with _STATE_SYNC_LOCK:
        return _ensure_mode_segment_states_locked(
            db,
            dp,
            mode,
            compute_cache_key_fn=compute_cache_key_fn,
            voice_latent_sig_fn=voice_latent_sig_fn,
            parse_prosody_fn=parse_prosody_fn,
            prosody_sig_fn=prosody_sig_fn,
            expressive_enabled=expressive_enabled,
        )


def _ensure_mode_segment_states_locked(
    db: Session,
    dp: DubbingProject,
    mode: str,
    *,
    compute_cache_key_fn: Callable[..., str],
    voice_latent_sig_fn: Callable[[Session, str], str],
    parse_prosody_fn: Callable[[Optional[str], str], Dict[str, Any]],
    prosody_sig_fn: Callable[..., str],
    expressive_enabled: bool = True,
) -> Dict[str, DubbingSegmentState]:
    norm = normalize_mode(mode, dp.mode)
    mode_paths = resolve_mode_paths(dp.project_id, norm)
    cache_dir = mode_paths["cache"]

    speakers_by_uuid: Dict[str, DubbingSpeaker] = {
        sp.speaker_uuid: sp
        for sp in db.scalars(
            select(DubbingSpeaker).where(DubbingSpeaker.dubbing_project_id == dp.id)
        ).all()
        if sp.speaker_uuid
    }
    segs: List[DubbingSegment] = list(
        db.scalars(
            select(DubbingSegment)
            .where(DubbingSegment.dubbing_project_id == dp.id)
            .order_by(DubbingSegment.segment_index)
        ).all()
    )
    existing_states: Dict[str, DubbingSegmentState] = {
        st.subtitle_segment_id: st
        for st in db.scalars(
            select(DubbingSegmentState).where(
                DubbingSegmentState.dubbing_project_id == dp.id,
                DubbingSegmentState.mode == norm,
            )
        ).all()
    }

    latent_cache: Dict[str, str] = {}
    result: Dict[str, DubbingSegmentState] = {}
    seen_sub_ids: set[str] = set()
    dirty = False

    for seg in segs:
        seen_sub_ids.add(seg.subtitle_segment_id)
        target = resolve_segment_target_voice(seg, speakers_by_uuid, dp, norm)
        eff_voice = target["voice_id"]
        eff_provider = target["provider"]
        eff_model_id = target["model_id"]
        eff_style = target["style"]
        eff_rate = target["speech_rate"]
        eff_vol = target["volume"]

        text = seg.translated_text or ""
        seg_prosody = (
            parse_prosody_fn(seg.prosody_json, text)
            if (expressive_enabled and seg.prosody_json)
            else None
        )
        p_sig = prosody_sig_fn(seg_prosody, expressive_enabled=expressive_enabled) if seg_prosody else ""
        p_spoken = seg_prosody.get("spoken_text") if seg_prosody else None
        p_style = str(seg_prosody.get("style") or eff_style) if seg_prosody else eff_style

        if eff_voice not in latent_cache:
            latent_cache[eff_voice] = voice_latent_sig_fn(db, eff_voice)
        ck = compute_cache_key_fn(
            text=text,
            provider_id=eff_provider,
            model_id=eff_model_id,
            voice_id=eff_voice,
            language=dp.language_code,
            style=p_style,
            speed=eff_rate,
            latent_sig=latent_cache[eff_voice],
            spoken_text=p_spoken,
            prosody_sig=p_sig,
        )
        cached_wav = cache_dir / f"{ck}.wav"
        is_unassigned_multi = (
            norm == "multi_speaker"
            and not seg.speaker_uuid
            and not (seg.voice_override_id or "").strip()
        )
        has_exact_cache = (
            (not is_unassigned_multi)
            and bool(text.strip())
            and cached_wav.is_file()
            and cached_wav.stat().st_size > 44
        )

        st = existing_states.get(seg.subtitle_segment_id)
        is_credit_seg = seg.review_status == "skipped_credit" or is_credit_or_metadata_line(seg.source_text, text)
        if st is None:
            init_status = "SKIPPED" if (not text.strip() or is_credit_seg or (norm == "single_voice" and seg.generation_status == "SKIPPED")) else ("CACHED" if has_exact_cache else "PENDING")
            import uuid as _uuid
            stmt_ins = (
                sqlite_insert(DubbingSegmentState)
                .values(
                    id=str(_uuid.uuid4()),
                    dubbing_project_id=dp.id,
                    project_id=dp.project_id,
                    dubbing_segment_id=seg.id,
                    subtitle_segment_id=seg.subtitle_segment_id,
                    mode=norm,
                    voice_id=eff_voice,
                    style=eff_style,
                    provider=eff_provider,
                    model_id=eff_model_id,
                    cache_key=ck,
                    audio_asset_path=str(cached_wav) if has_exact_cache else None,
                    synced_audio_path=None,
                    playback_rate=eff_rate,
                    volume=eff_vol,
                    offset_ms=seg.offset_ms or 0,
                    generation_status=init_status,
                    rate_locked=bool(seg.rate_locked),
                )
                .on_conflict_do_nothing(
                    index_elements=["dubbing_project_id", "subtitle_segment_id", "mode"]
                )
            )
            db.execute(stmt_ins)
            st = db.scalar(
                select(DubbingSegmentState).where(
                    DubbingSegmentState.dubbing_project_id == dp.id,
                    DubbingSegmentState.subtitle_segment_id == seg.subtitle_segment_id,
                    DubbingSegmentState.mode == norm,
                )
            )
            dirty = True
        else:
            st.dubbing_segment_id = seg.id
            voice_or_key_changed = (
                st.voice_id != eff_voice
                or st.provider != eff_provider
                or st.model_id != eff_model_id
                or st.style != eff_style
                or st.cache_key != ck
            )
            if voice_or_key_changed:
                # Preserve existing synced audio when only legacy metadata differs on single_voice
                # and cache_key matches prior DubbingSegment cache_key with identical voice/text.
                keep_legacy_single = (
                    norm == "single_voice"
                    and st.voice_id == eff_voice
                    and st.provider == eff_provider
                    and st.generation_status == "SYNCED"
                    and _file_exists(st.synced_audio_path)
                    and seg.cache_key == st.cache_key
                )
                st.voice_id = eff_voice
                st.provider = eff_provider
                st.model_id = eff_model_id
                st.style = eff_style
                st.cache_key = ck
                if not keep_legacy_single and st.generation_status != "SKIPPED":
                    if has_exact_cache:
                        st.audio_asset_path = str(cached_wav)
                        st.synced_audio_path = None
                        st.generation_status = "CACHED"
                        st.error_message = None
                    else:
                        st.audio_asset_path = None
                        st.synced_audio_path = None
                        st.generation_status = "PENDING"
                        st.error_message = None
                dirty = True
            elif not text.strip() or is_credit_seg:
                if st.generation_status != "SKIPPED":
                    st.generation_status = "SKIPPED"
                    if is_credit_seg:
                        st.sync_warning = CREDIT_SKIP_REASON
                    st.error_message = None
                    dirty = True
            elif st.generation_status == "PENDING" and has_exact_cache:
                st.audio_asset_path = str(cached_wav)
                st.generation_status = "CACHED"
                dirty = True
            elif is_unassigned_multi and st.generation_status == "CACHED":
                st.audio_asset_path = None
                st.generation_status = "PENDING"
                dirty = True
            elif st.generation_status == "SYNCED" and not _file_exists(st.synced_audio_path):
                st.synced_audio_path = None
                if has_exact_cache:
                    st.audio_asset_path = str(cached_wav)
                    st.generation_status = "CACHED"
                else:
                    st.generation_status = "PENDING"
                dirty = True

        result[seg.subtitle_segment_id] = st

    # Remove orphan mode states whose subtitle segment was deleted
    for old_sub_id, old_st in existing_states.items():
        if old_sub_id not in seen_sub_ids:
            db.delete(old_st)
            dirty = True

    if dirty:
        db.flush()
    return result


def compute_mode_counts(states: List[DubbingSegmentState]) -> Dict[str, int]:
    return {
        "total": len(states),
        "pending": sum(1 for s in states if s.generation_status == "PENDING"),
        "processing": sum(1 for s in states if s.generation_status == "PROCESSING"),
        "completed": sum(1 for s in states if s.generation_status in {"COMPLETED", "SYNCED"}),
        "failed": sum(1 for s in states if s.generation_status == "FAILED"),
        "cached": sum(1 for s in states if s.generation_status == "CACHED"),
        "skipped": sum(1 for s in states if s.generation_status == "SKIPPED"),
    }


def _mode_synced_disk_usage(project_id: str, mode: str) -> Dict[str, Any]:
    paths = resolve_mode_paths(project_id, mode)
    seg_dir = paths["segments"]
    wavs = [f for f in seg_dir.iterdir() if f.is_file() and f.suffix.lower() == ".wav"] if seg_dir.is_dir() else []
    total_bytes = sum(f.stat().st_size for f in wavs)
    return {
        "file_count": len(wavs),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }


def summarize_mode_state(db: Session, dp: DubbingProject, mode: str) -> Dict[str, Any]:
    """Return lightweight status summary for one mode without regenerating anything."""
    norm = normalize_mode(mode, dp.mode)
    states = list(
        db.scalars(
            select(DubbingSegmentState).where(
                DubbingSegmentState.dubbing_project_id == dp.id,
                DubbingSegmentState.mode == norm,
            )
        ).all()
    )
    seg_total = db.scalar(
        select(func.count(DubbingSegment.id)).where(DubbingSegment.dubbing_project_id == dp.id)
    ) or 0
    if not states and seg_total > 0:
        counts = {
            "total": int(seg_total),
            "pending": int(seg_total),
            "processing": 0,
            "completed": 0,
            "failed": 0,
            "cached": 0,
            "skipped": 0,
        }
    else:
        counts = compute_mode_counts(states)

    mixed_p = get_mode_mixed_path(dp, norm)
    has_mode_audio = counts["completed"] > 0 or any(
        st.generation_status in {"COMPLETED", "SYNCED", "CACHED"}
        and bool(st.synced_audio_path and Path(st.synced_audio_path).is_file())
        for st in states
    )
    disk = _mode_synced_disk_usage(dp.project_id, norm)
    return {
        "mode": norm,
        "counts": counts,
        "mixed_audio_available": bool(has_mode_audio and mixed_p is not None and mixed_p.is_file()),
        "mixed_audio_path": str(mixed_p) if mixed_p else None,
        "mixed_size_mb": round(mixed_p.stat().st_size / (1024 * 1024), 2) if mixed_p else 0.0,
        "updated_at": get_mode_updated_at(dp, norm),
        "synced_disk": disk,
    }


def clear_mode_synced_audio(db: Session, dp: DubbingProject, mode: str) -> Dict[str, Any]:
    """Delete synced WAV files ONLY for the specified mode. Preserves shared TTS cache & opposite mode."""
    norm = normalize_mode(mode, dp.mode)
    mode_paths = resolve_mode_paths(dp.project_id, norm)
    seg_dir = mode_paths["segments"].resolve()
    removed = 0
    freed = 0
    if seg_dir.is_dir():
        for f in seg_dir.iterdir():
            if not f.is_file() or f.suffix.lower() != ".wav":
                continue
            resolved = f.resolve()
            if not resolved.is_relative_to(seg_dir):
                continue
            sz = resolved.stat().st_size
            try:
                resolved.unlink(missing_ok=True)
                removed += 1
                freed += sz
            except OSError:
                pass

    states = db.scalars(
        select(DubbingSegmentState).where(
            DubbingSegmentState.dubbing_project_id == dp.id,
            DubbingSegmentState.mode == norm,
        )
    ).all()
    for st in states:
        # Only clear paths inside this mode's directory (never touch shared cache/)
        st.synced_audio_path = None
        if st.generation_status in {"SYNCED", "COMPLETED"}:
            has_cache = _file_exists(st.audio_asset_path)
            st.generation_status = "CACHED" if has_cache else "PENDING"
    db.flush()
    return {
        "cleared": True,
        "mode": norm,
        "removed_files": removed,
        "freed_bytes": freed,
        "freed_mb": round(freed / (1024 * 1024), 2),
        "shared_cache_preserved": True,
    }


def reset_mode_dubbing(db: Session, dp: DubbingProject, mode: str) -> Dict[str, Any]:
    """Completely wipe one dubbing mode (synced WAVs, mixed M4A, unshared cache WAVs, and DB states).

    Strictly preserves the opposite mode, source video, subtitles, translations, stems, and speaker diarization.
    """
    norm = normalize_mode(mode, dp.mode)
    other = "multi_speaker" if norm == "single_voice" else "single_voice"
    mode_paths = resolve_mode_paths(dp.project_id, norm)
    proj_root = resolve_project_dubbing_paths(dp.project_id)["root"].resolve()
    cache_dir = mode_paths["cache"].resolve()
    seg_dir = mode_paths["segments"].resolve()
    exports_dir = mode_paths["exports"].resolve()

    removed_files = 0
    removed_cache_files = 0
    freed_bytes = 0

    # 1. Remove ALL synced WAV files for this mode
    if seg_dir.is_dir():
        for f in list(seg_dir.iterdir()):
            if not f.is_file() or f.suffix.lower() != ".wav":
                continue
            resolved = f.resolve()
            if not resolved.is_relative_to(seg_dir):
                continue
            sz = resolved.stat().st_size
            try:
                resolved.unlink(missing_ok=True)
                removed_files += 1
                freed_bytes += sz
            except OSError:
                pass

    # 2. Remove mixed & temporary dialogue audio files for this mode (+ obsolete legacy mixed_preview.*)
    deleted_names = {
        mode_paths["mixed_m4a"].name,
        mode_paths["dialogue_wav"].name,
        "mixed_preview.m4a",
        "mixed_preview.wav",
    }
    for cand in (
        mode_paths["mixed_m4a"],
        mode_paths["dialogue_wav"],
        exports_dir / "mixed_preview.m4a",
        exports_dir / "mixed_preview.wav",
    ):
        try:
            resolved = cand.resolve()
            if resolved.is_relative_to(proj_root) and resolved.is_file():
                sz = resolved.stat().st_size
                resolved.unlink(missing_ok=True)
                removed_files += 1
                freed_bytes += sz
        except OSError:
            pass

    if norm == "single_voice":
        dp.mixed_single_audio_path = None
        dp.single_updated_at = None
    else:
        dp.mixed_multi_audio_path = None
        dp.multi_updated_at = None
    if normalize_mode(dp.mode) == norm or (
        dp.mixed_audio_path and Path(dp.mixed_audio_path).name in deleted_names
    ):
        dp.mixed_audio_path = None

    # 3. Collect cache files referenced by the opposite mode so we NEVER break the opposite mode
    other_states = list(
        db.scalars(
            select(DubbingSegmentState).where(
                DubbingSegmentState.dubbing_project_id == dp.id,
                DubbingSegmentState.mode == other,
            )
        ).all()
    )
    other_cache_paths: set[str] = set()
    other_cache_keys: set[str] = set()
    for ost in other_states:
        if ost.audio_asset_path:
            try:
                other_cache_paths.add(str(Path(ost.audio_asset_path).resolve()))
            except Exception:
                pass
        if ost.cache_key:
            other_cache_keys.add(ost.cache_key)

    # 4. Reset ALL states for this mode to clean PENDING and delete unshared cache WAVs
    states = list(
        db.scalars(
            select(DubbingSegmentState).where(
                DubbingSegmentState.dubbing_project_id == dp.id,
                DubbingSegmentState.mode == norm,
            )
        ).all()
    )
    target_cache_files: set[Path] = set()
    preserved_shared_cache = 0
    for st in states:
        if st.cache_key and st.cache_key in other_cache_keys:
            preserved_shared_cache += 1
        elif st.audio_asset_path:
            try:
                if str(Path(st.audio_asset_path).resolve()) in other_cache_paths:
                    preserved_shared_cache += 1
            except Exception:
                pass
        if st.audio_asset_path:
            p = Path(st.audio_asset_path)
            try:
                rp = p.resolve()
                if rp.is_relative_to(cache_dir) and str(rp) not in other_cache_paths:
                    target_cache_files.add(rp)
            except Exception:
                pass
        if st.cache_key and st.cache_key not in other_cache_keys:
            cp = (cache_dir / f"{st.cache_key}.wav").resolve()
            if cp.is_relative_to(cache_dir) and str(cp) not in other_cache_paths:
                target_cache_files.add(cp)

        st.cache_key = None
        st.audio_asset_path = None
        st.synced_audio_path = None
        st.audio_duration_ms = None
        st.effective_start_ms = None
        st.effective_end_ms = None
        st.sync_warning = None
        st.error_message = None
        if st.generation_status != "SKIPPED":
            st.generation_status = "PENDING"

    # Also remove any orphaned WAV files inside cache/ that are not referenced by the opposite mode
    if cache_dir.is_dir():
        for cf in list(cache_dir.iterdir()):
            if not cf.is_file() or cf.suffix.lower() != ".wav":
                continue
            try:
                rcf = cf.resolve()
                if (
                    rcf.is_relative_to(cache_dir)
                    and str(rcf) not in other_cache_paths
                    and rcf.stem not in other_cache_keys
                ):
                    target_cache_files.add(rcf)
            except Exception:
                pass

    for cf in target_cache_files:
        if cf.is_file():
            sz = cf.stat().st_size
            try:
                cf.unlink(missing_ok=True)
                removed_cache_files += 1
                freed_bytes += sz
            except OSError:
                pass

    # Mirror clean reset onto legacy DubbingSegment columns ONLY when wiping single_voice
    if norm == "single_voice":
        for seg in db.scalars(
            select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)
        ).all():
            seg.cache_key = None
            seg.audio_asset_path = None
            seg.synced_audio_path = None
            seg.audio_duration_ms = None
            seg.effective_start_ms = None
            seg.effective_end_ms = None
            seg.sync_warning = None
            seg.error_message = None
            if seg.generation_status != "SKIPPED":
                seg.generation_status = "PENDING"

    # Update project status if neither mode has a mixed file left
    if not dp.mixed_single_audio_path and not dp.mixed_multi_audio_path:
        dp.status = "DRAFT"

    db.flush()
    return {
        "reset": True,
        "mode": norm,
        "removed_files": removed_files,
        "removed_cache_files": removed_cache_files,
        "preserved_shared_cache": preserved_shared_cache,
        "freed_bytes": freed_bytes,
        "freed_mb": round(freed_bytes / (1024 * 1024), 2),
    }


def get_voice_usage_report(db: Session, voice_id: str) -> Dict[str, Any]:
    """Find every project, speaker, or sentence override referencing a voice_id."""
    vid = (voice_id or "").strip()
    if not vid:
        return {"voice_id": vid, "in_use": False, "usage_count": 0, "items": []}

    proj_names: Dict[str, str] = {
        p.id: p.name for p in db.scalars(select(Project)).all()
    }
    dp_to_proj: Dict[str, str] = {
        dp.id: dp.project_id for dp in db.scalars(select(DubbingProject)).all()
    }

    items: List[Dict[str, Any]] = []
    for dp in db.scalars(select(DubbingProject).where(DubbingProject.default_voice_id == vid)).all():
        items.append({
            "kind": "project_default",
            "project_id": dp.project_id,
            "project_name": proj_names.get(dp.project_id, dp.project_id),
            "label": "Giọng mặc định dự án",
        })
    for sp in db.scalars(
        select(DubbingSpeaker).where(DubbingSpeaker.voice_id == vid, DubbingSpeaker.status != "merged")
    ).all():
        pid = dp_to_proj.get(sp.dubbing_project_id, "")
        items.append({
            "kind": "speaker",
            "project_id": pid,
            "project_name": proj_names.get(pid, pid),
            "speaker_uuid": sp.speaker_uuid,
            "label": f"Người nói: {sp.display_name}",
        })
    override_rows = db.scalars(
        select(DubbingSegment).where(DubbingSegment.voice_override_id == vid)
    ).all()
    by_proj_ov: Dict[str, int] = {}
    for seg in override_rows:
        pid = dp_to_proj.get(seg.dubbing_project_id, "")
        by_proj_ov[pid] = by_proj_ov.get(pid, 0) + 1
    for pid, cnt in by_proj_ov.items():
        items.append({
            "kind": "segment_override",
            "project_id": pid,
            "project_name": proj_names.get(pid, pid),
            "count": cnt,
            "label": f"{cnt} câu gán giọng riêng",
        })

    return {
        "voice_id": vid,
        "in_use": len(items) > 0,
        "usage_count": len(items),
        "items": items,
    }
