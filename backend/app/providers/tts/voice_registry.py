"""Voice registry & speaker mapping service for Local TTS."""
from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import get_ffmpeg_path, get_ffprobe_path, get_settings
from app.models import DubbingProject, DubbingSpeaker, TTSVoice
from app.providers.tts import get_tts_provider, list_tts_providers
from app.providers.tts.audio_result import TTSVoiceProfile
from app.security.validators import ValidationError, resolve_safe_path, sanitize_filename

ALLOWED_REF_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
VALID_AGE_GROUPS = {"child", "young", "middle_aged", "elderly", "unknown"}
VALID_GENDERS = {"male", "female", "neutral", "unknown"}
VALID_VOICE_TONES = {"low", "medium", "high", "bright", "husky", "warm"}
VALID_VOICE_STYLES = {
    "natural",
    "narration",
    "storytelling",
    "authoritative",
    "gentle",
    "humorous",
    "expressive",
}


def _infer_preset_metadata(v: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize rich metadata WITHOUT inventing age_group or forcing fake accents."""
    desc = str(v.get("description") or "")
    desc_low = desc.lower()
    raw_gender = str(v.get("gender") or "").strip().lower()
    if raw_gender not in VALID_GENDERS:
        if desc_low.startswith("nam ") or "· nam ·" in f"· {desc_low}":
            raw_gender = "male"
        elif desc_low.startswith("nữ ") or "· nữ ·" in f"· {desc_low}":
            raw_gender = "female"
        else:
            raw_gender = "unknown"

    # Accent is informational only (NEVER used for ranking).
    accent_val = str(v.get("accent") or "").strip() or None
    if not accent_val:
        parts = [p.strip() for p in desc.split("·")]
        for p in parts:
            if p in {"Bắc", "Trung", "Nam"}:
                accent_val = p
                break

    style_tag = str(v.get("style_tag") or "").strip().lower()
    styles: List[str] = []
    if style_tag == "doc_truyen" or "kể chuyện" in desc_low or "đọc truyện" in desc_low:
        styles.extend(["storytelling", "narration"])
    elif style_tag == "tin_tuc" or "tin tức" in desc_low:
        styles.append("authoritative")
    if "tự nhiên" in desc_low or not styles:
        styles.append("natural")
    if "ấm" in desc_low or "nhẹ" in desc_low:
        styles.append("gentle")
    if "biểu cảm" in desc_low or "bựa" in str(v.get("display_name") or "").lower():
        styles.append("humorous")
    # Deduplicate preserving order
    styles = [s for i, s in enumerate(styles) if s in VALID_VOICE_STYLES and s not in styles[:i]]

    tones: List[str] = []
    if "trầm" in desc_low:
        tones.append("low")
    if "sáng" in desc_low:
        tones.append("bright")
    if "khàn" in desc_low:
        tones.append("husky")
    if "ấm" in desc_low:
        tones.append("warm")
    if not tones and raw_gender == "male":
        tones.append("low")
    elif not tones and raw_gender == "female":
        tones.append("medium")

    return {
        "gender": raw_gender,
        "accent": accent_val,
        "age_group": "unknown",  # NEVER fabricate age_group for presets lacking official age metadata
        "voice_tone": tones,
        "style": styles or ["natural"],
    }

# Curated balanced default preset set (10/25 VieNeu v3 Turbo voices):
# 5 male / 5 female · 4 Bắc / 2 Trung / 4 Nam · Tự nhiên / Kể chuyện / Tin tức.
CURATED_VIENEU_VOICE_IDS = (
    "Hải Đăng",
    "Thiện Minh",
    "Trúc Ly",
    "Mai Anh",
    "Quang Sơn",
    "Ngọc Trân",
    "Thái Sơn",
    "Minh Triết",
    "Thùy Dung",
    "Thục Đoan",
)

# All 25 preset voices are enabled by default for multi-speaker dubbing.
DEFAULT_DISABLED_VIENEU_VOICE_IDS: tuple[str, ...] = ()


def resolve_project_dubbing_paths(project_id: str) -> Dict[str, Path]:
    """Return validated per-project dubbing subdirectories under storage/dubbing/<project_id>/."""
    settings = get_settings()
    settings.ensure_storage_dirs()
    safe_proj_dir = resolve_safe_path(settings.dubbing_dir, sanitize_filename(project_id, fallback="invalid"))
    paths = {
        "root": safe_proj_dir,
        "segments": resolve_safe_path(safe_proj_dir, "segments"),
        "voices": resolve_safe_path(safe_proj_dir, "voices"),
        "cache": resolve_safe_path(safe_proj_dir, "cache"),
        "exports": resolve_safe_path(safe_proj_dir, "exports"),
        "previews": resolve_safe_path(safe_proj_dir, "previews"),
        "stems": resolve_safe_path(safe_proj_dir, "stems"),
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def resolve_shared_preview_dir() -> Path:
    settings = get_settings()
    settings.ensure_storage_dirs()
    d = resolve_safe_path(settings.dubbing_dir, "_voice_previews")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _probe_audio_file(audio_path: Path) -> Dict[str, Any]:
    ffprobe = get_ffprobe_path()
    if not ffprobe:
        raise RuntimeError("Không tìm thấy FFprobe để kiểm tra file audio tham chiếu.")
    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, shell=False)
    if proc.returncode != 0:
        raise ValidationError("File audio tham chiếu không hợp lệ hoặc bị hỏng.")
    data = json.loads(proc.stdout or "{}")
    fmt = data.get("format") or {}
    audio_streams = [s for s in (data.get("streams") or []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise ValidationError("File không chứa stream âm thanh hợp lệ.")
    dur = float(fmt.get("duration") or audio_streams[0].get("duration") or 0.0)
    sr = int(audio_streams[0].get("sample_rate") or 0)
    return {"duration_seconds": round(dur, 3), "sample_rate": sr, "channels": int(audio_streams[0].get("channels") or 1)}


def _prepare_reference_clip(
    src_path: Path,
    dst_wav: Path,
    *,
    clip_start_sec: Optional[float] = None,
    clip_end_sec: Optional[float] = None,
) -> Dict[str, Any]:
    meta = _probe_audio_file(src_path)
    total_dur = float(meta["duration_seconds"])
    start_s = max(0.0, float(clip_start_sec or 0.0))
    end_s = float(clip_end_sec) if clip_end_sec is not None else total_dur
    if end_s <= start_s:
        raise ValidationError("Khoảng cắt audio tham chiếu không hợp lệ (thời điểm kết thúc phải lớn hơn bắt đầu).")

    clipped_dur = min(total_dur - start_s, end_s - start_s)
    if clipped_dur < 1.5:
        raise ValidationError("Audio tham chiếu quá ngắn (< 1.5 giây). Khuyến nghị từ 3 đến 15 giây.")
    if clipped_dur > 30.0:
        raise ValidationError("Audio tham chiếu quá dài (> 30 giây). Vui lòng cắt gọn 3–15 giây để đảm bảo tốc độ & chất lượng.")

    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg để chuẩn hóa file audio tham chiếu.")

    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{clipped_dur:.3f}",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, shell=False)
    if proc.returncode != 0 or not dst_wav.is_file():
        raise ValidationError("Không thể giải mã/chuẩn hóa audio tham chiếu sang WAV.")

    norm_meta = _probe_audio_file(dst_wav)
    return {
        "duration_seconds": norm_meta["duration_seconds"],
        "sample_rate": norm_meta["sample_rate"],
        "clip_start_sec": round(start_s, 3),
        "clip_end_sec": round(start_s + clipped_dur, 3),
    }


def list_all_voices(
    db: Session,
    *,
    provider_id: Optional[str] = None,
    project_id: Optional[str] = None,
    include_presets: bool = True,
    include_disabled: bool = False,
) -> Dict[str, Any]:
    from app.services.settings_service import get_app_config

    app_cfg = get_app_config(db)
    local_cfg = app_cfg.get("local_tts") or {}
    disabled_set = {str(x) for x in (local_cfg.get("disabled_voice_ids") or []) if x}
    custom_descs = local_cfg.get("voice_descriptions") or {}
    custom_meta_map = local_cfg.get("voice_metadata") or {}

    voices: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if include_presets:
        target_providers = [get_tts_provider(provider_id)] if provider_id else list_tts_providers()
        for prov in target_providers:
            st = prov.get_engine_status()
            if not st.installed:
                warnings.append(f"{prov.engine_id}: chưa cài đặt môi trường.")
                continue
            if not st.model_cached and not st.model_loaded:
                # Avoid auto-downloading huge models just on listing when uncached
                for v in _static_curated_presets(prov.engine_id):
                    voices.append(v.to_dict())
                continue
            try:
                for vp in prov.list_voices():
                    voices.append(vp.to_dict())
            except Exception as exc:
                warnings.append(f"{prov.engine_id}: {exc}")
                for v in _static_curated_presets(prov.engine_id):
                    voices.append(v.to_dict())

    stmt = select(TTSVoice).order_by(TTSVoice.created_at.desc())
    if provider_id:
        stmt = stmt.where(TTSVoice.provider_id == provider_id)
    cloned_rows = db.scalars(stmt).all()
    for row in cloned_rows:
        if row.project_id and project_id and row.project_id != project_id and not row.allow_global_reuse:
            continue
        if row.project_id and not project_id and not row.allow_global_reuse:
            continue
        meta = {}
        try:
            meta = json.loads(row.metadata_json or "{}")
        except Exception:
            meta = {}
        voices.append(
            TTSVoiceProfile(
                voice_id=row.voice_id,
                provider_id=row.provider_id,
                display_name=row.display_name,
                gender=row.gender,
                language=row.language,
                accent=row.accent,
                voice_type="CLONED" if row.voice_type == "CLONED" else "PRESET",
                reference_audio_path=row.reference_audio_path,
                model_version=row.model_version,
                description=str(meta.get("description") or "Giọng clone cục bộ trong dự án"),
                project_id=row.project_id,
                created_at=row.created_at.isoformat() if row.created_at else None,
                metadata={
                    **meta,
                    "allow_global_reuse": row.allow_global_reuse,
                    "clip_start_sec": row.clip_start_sec,
                    "clip_end_sec": row.clip_end_sec,
                    "latent_path": row.latent_path,
                    "db_id": row.id,
                },
            ).to_dict()
        )

    final_voices: List[Dict[str, Any]] = []
    for v in voices:
        vid = str(v.get("voice_id") or "")
        is_disabled = vid in disabled_set
        if is_disabled and not include_disabled:
            continue
        is_custom = str(v.get("voice_type") or "").upper() == "CLONED"
        inferred = _infer_preset_metadata(v)
        stored_meta = v.get("metadata") if isinstance(v.get("metadata"), dict) else {}
        override = custom_meta_map.get(vid) if isinstance(custom_meta_map.get(vid), dict) else {}

        eff_gender = str(override.get("gender") or stored_meta.get("gender") or inferred["gender"] or "unknown").lower()
        if eff_gender not in VALID_GENDERS:
            eff_gender = "unknown"
        eff_age = str(override.get("age_group") or stored_meta.get("age_group") or inferred["age_group"] or "unknown").lower()
        if eff_age not in VALID_AGE_GROUPS:
            eff_age = "unknown"
        raw_tones = override.get("voice_tone") if isinstance(override.get("voice_tone"), list) else (
            stored_meta.get("voice_tone") if isinstance(stored_meta.get("voice_tone"), list) else inferred["voice_tone"]
        )
        raw_styles = override.get("style") if isinstance(override.get("style"), list) else (
            stored_meta.get("style") if isinstance(stored_meta.get("style"), list) else inferred["style"]
        )
        eff_tones = [str(t).strip().lower() for t in raw_tones if str(t).strip().lower() in VALID_VOICE_TONES]
        eff_styles = [str(s).strip().lower() for s in raw_styles if str(s).strip().lower() in VALID_VOICE_STYLES]
        eff_desc = str(
            override.get("description")
            or (custom_descs.get(vid) if str(custom_descs.get(vid) or "").strip() else "")
            or v.get("description")
            or ""
        ).strip()

        v["source"] = "clone" if is_custom else f"{v.get('provider_id') or 'vieneu'}_preset"
        v["is_custom"] = is_custom
        v["gender"] = eff_gender
        v["age_group"] = eff_age
        v["voice_tone"] = eff_tones
        v["style"] = eff_styles
        v["accent"] = v.get("accent") or inferred["accent"]
        v["description"] = eff_desc
        v["is_disabled"] = is_disabled
        final_voices.append(v)

    return {"voices": final_voices, "warnings": warnings}


def get_voice_library_for_ai(db: Session, project_id: str) -> List[Dict[str, Any]]:
    """Return actual installed & available Voice Library entries for Gemini Smart Speaker Mapping."""
    res = list_all_voices(db, project_id=project_id, include_presets=True, include_disabled=False)
    status_by_engine: Dict[str, Any] = {}
    for prov in list_tts_providers():
        status_by_engine[prov.engine_id] = prov.get_engine_status()

    items: List[Dict[str, Any]] = []
    for v in res.get("voices") or []:
        eng_id = str(v.get("provider_id") or "vieneu")
        st = status_by_engine.get(eng_id)
        installed_ok = bool(st.installed) if st else False
        # Cloned voices need their reference/latent file; preset voices need cached/loaded model or installed runtime
        available_ok = installed_ok and (
            v.get("voice_type") == "CLONED" or bool(st and (st.model_cached or st.model_loaded))
        )
        items.append(
            {
                "voice_id": v.get("voice_id"),
                "voice_name": v.get("display_name") or v.get("voice_id"),
                "engine": "VieNeu-TTS" if eng_id == "vieneu" else eng_id,
                "provider_id": eng_id,
                "voice_type": v.get("voice_type") or "PRESET",
                "gender": v.get("gender") or "unknown",
                "language": v.get("language") or "vi",
                "accent": v.get("accent") or "",
                "style": v.get("style_tag") or "",
                "description": v.get("description") or "",
                "installed_status": installed_ok,
                "available_status": available_ok,
            }
        )
    return items


def set_voice_hidden(db: Session, voice_id: str, hidden: bool) -> Dict[str, Any]:
    """Hide or restore a preset voice in Voice Library without deleting model weights."""
    from app.services.settings_service import get_app_config, update_app_config

    cfg = get_app_config(db)
    local_cfg = dict(cfg.get("local_tts") or {})
    disabled = [str(x) for x in (local_cfg.get("disabled_voice_ids") or []) if x]
    if hidden:
        if voice_id not in disabled:
            disabled.append(voice_id)
    else:
        disabled = [x for x in disabled if x != voice_id]
    local_cfg["disabled_voice_ids"] = disabled
    update_app_config(db, {"local_tts": local_cfg})
    return {"ok": True, "voice_id": voice_id, "hidden": hidden}


def update_voice_metadata(
    db: Session,
    voice_id: str,
    *,
    description: Optional[str] = None,
    gender: Optional[str] = None,
    accent: Optional[str] = None,
    age_group: Optional[str] = None,
    voice_tone: Optional[List[str]] = None,
    style: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Update voice metadata (presets stored in app_config, clones in TTSVoice)."""
    from app.services.settings_service import get_app_config, update_app_config

    clean_gender: Optional[str] = None
    if gender is not None:
        g = gender.strip().lower()
        clean_gender = g if g in VALID_GENDERS else "unknown"

    clean_age: Optional[str] = None
    if age_group is not None:
        a = age_group.strip().lower()
        clean_age = a if a in VALID_AGE_GROUPS else "unknown"

    clean_tones: Optional[List[str]] = None
    if voice_tone is not None:
        clean_tones = [str(t).strip().lower() for t in voice_tone if str(t).strip().lower() in VALID_VOICE_TONES]

    clean_styles: Optional[List[str]] = None
    if style is not None:
        clean_styles = [str(s).strip().lower() for s in style if str(s).strip().lower() in VALID_VOICE_STYLES]

    row = db.scalar(select(TTSVoice).where(TTSVoice.voice_id == voice_id))
    if row:
        if clean_gender is not None:
            row.gender = clean_gender
        if accent is not None:
            row.accent = accent.strip() or None
        try:
            meta = json.loads(row.metadata_json or "{}")
        except Exception:
            meta = {}
        if description is not None:
            meta["description"] = description.strip()
        if clean_gender is not None:
            meta["gender"] = clean_gender
        if clean_age is not None:
            meta["age_group"] = clean_age
        if clean_tones is not None:
            meta["voice_tone"] = clean_tones
        if clean_styles is not None:
            meta["style"] = clean_styles
        row.metadata_json = json.dumps(meta, ensure_ascii=False)
        db.flush()

    cfg = get_app_config(db)
    local_cfg = dict(cfg.get("local_tts") or {})
    meta_map = dict(local_cfg.get("voice_metadata") or {})
    entry = dict(meta_map.get(voice_id) or {})
    if description is not None:
        descs = dict(local_cfg.get("voice_descriptions") or {})
        if description.strip():
            descs[voice_id] = description.strip()
            entry["description"] = description.strip()
        else:
            descs.pop(voice_id, None)
            entry.pop("description", None)
        local_cfg["voice_descriptions"] = descs
    if clean_gender is not None:
        entry["gender"] = clean_gender
    if clean_age is not None:
        entry["age_group"] = clean_age
    if clean_tones is not None:
        entry["voice_tone"] = clean_tones
    if clean_styles is not None:
        entry["style"] = clean_styles
    if entry:
        meta_map[voice_id] = entry
        local_cfg["voice_metadata"] = meta_map
    update_app_config(db, {"local_tts": local_cfg})

    return {
        "ok": True,
        "voice_id": voice_id,
        "description": description if description is not None else entry.get("description", ""),
        "gender": clean_gender or entry.get("gender"),
        "age_group": clean_age or entry.get("age_group"),
        "voice_tone": clean_tones if clean_tones is not None else entry.get("voice_tone", []),
        "style": clean_styles if clean_styles is not None else entry.get("style", []),
    }


def _static_curated_presets(engine_id: str) -> List[TTSVoiceProfile]:
    """Static curated metadata returned only before first HF model download completes."""
    if engine_id == "vieneu":
        presets = [
            ("Hải Đăng", "male", "Bắc", 1, "tu_nhien", "Nam · Bắc · Phong cách tự nhiên (Mặc định)"),
            ("Thiện Minh", "male", "Bắc", 2, "doc_truyen", "Nam · Bắc · Phong cách kể chuyện"),
            ("Trúc Ly", "female", "Bắc", 3, "tu_nhien", "Nữ · Bắc · Phong cách tự nhiên"),
            ("Mai Anh", "female", "Bắc", 4, "tin_tuc", "Nữ · Bắc · Phong cách tin tức"),
            ("Quang Sơn", "male", "Trung", 5, "tu_nhien", "Nam · Trung · Phong cách tự nhiên"),
            ("Ngọc Trân", "female", "Trung", 6, "tu_nhien", "Nữ · Trung · Phong cách tự nhiên"),
            ("Thái Sơn", "male", "Nam", 7, "doc_truyen", "Nam · Nam · Phong cách kể chuyện"),
            ("Minh Triết", "male", "Nam", 8, "tin_tuc", "Nam · Nam · Phong cách tin tức"),
            ("Thùy Dung", "female", "Nam", 9, "tin_tuc", "Nữ · Nam · Phong cách tin tức"),
            ("Thục Đoan", "female", "Nam", 10, "doc_truyen", "Nữ · Nam · Phong cách kể chuyện"),
        ]
        return [
            TTSVoiceProfile(
                voice_id=name,
                provider_id="vieneu",
                display_name=name,
                gender=gender,
                language="vi",
                accent=accent,
                voice_type="PRESET",
                model_version="v3-turbo",
                description=desc,
                featured_rank=rank,
                style_tag=style_tag,
            )
            for name, gender, accent, rank, style_tag, desc in presets
        ]
    return []


def create_cloned_voice(
    db: Session,
    *,
    project_id: str,
    provider_id: str,
    display_name: str,
    upload_filename: str,
    audio_bytes: bytes,
    gender: Optional[str] = None,
    accent: Optional[str] = None,
    clip_start_sec: Optional[float] = None,
    clip_end_sec: Optional[float] = None,
    allow_global_reuse: bool = False,
    denoise: bool = True,
) -> Dict[str, Any]:
    safe_name = sanitize_filename(upload_filename, fallback="reference.wav")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_REF_AUDIO_EXTENSIONS:
        raise ValidationError(f"Chỉ hỗ trợ file tham chiếu {', '.join(sorted(ALLOWED_REF_AUDIO_EXTENSIONS))}.")
    if len(audio_bytes) > 50 * 1024 * 1024:
        raise ValidationError("File tham chiếu vượt quá giới hạn 50 MB.")

    prov = get_tts_provider(provider_id)
    info = prov.get_model_info()
    if not info.supports_local_wav_cloning:
        raise ValidationError(
            f"Engine '{provider_id}' không hỗ trợ clone giọng cục bộ từ file âm thanh. Hãy chọn engine VieNeu-TTS."
        )

    proj_paths = resolve_project_dubbing_paths(project_id)
    voice_uid = uuid.uuid4().hex[:12]
    voice_id = f"clone_{voice_uid}"
    raw_path = resolve_safe_path(proj_paths["voices"], f"{voice_id}_raw{ext}")
    ref_wav = resolve_safe_path(proj_paths["voices"], f"{voice_id}_ref.wav")
    latent_npz = resolve_safe_path(proj_paths["voices"], f"{voice_id}_latent.npz")

    raw_path.write_bytes(audio_bytes)
    try:
        clip_meta = _prepare_reference_clip(
            raw_path,
            ref_wav,
            clip_start_sec=clip_start_sec,
            clip_end_sec=clip_end_sec,
        )
        profile = prov.clone_voice(
            reference_audio_path=ref_wav,
            display_name=display_name.strip() or f"Cloned Voice {voice_uid[:6]}",
            voice_id=voice_id,
            project_id=project_id,
            latent_output_path=latent_npz,
            denoise=denoise,
        )
    except Exception:
        ref_wav.unlink(missing_ok=True)
        latent_npz.unlink(missing_ok=True)
        raise
    finally:
        raw_path.unlink(missing_ok=True)

    db_voice = TTSVoice(
        voice_id=voice_id,
        provider_id=prov.engine_id,
        model_version=profile.model_version or "v3-turbo-onnx",
        display_name=profile.display_name,
        gender=gender or None,
        language="vi",
        accent=accent or None,
        voice_type="CLONED",
        project_id=project_id,
        allow_global_reuse=bool(allow_global_reuse),
        reference_audio_path=str(ref_wav),
        clip_start_sec=clip_meta["clip_start_sec"],
        clip_end_sec=clip_meta["clip_end_sec"],
        latent_path=str(latent_npz) if latent_npz.is_file() else None,
        metadata_json=json.dumps(
            {
                "duration_seconds": clip_meta["duration_seconds"],
                "sample_rate": clip_meta["sample_rate"],
                "denoise": denoise,
                "description": profile.description,
            },
            ensure_ascii=False,
        ),
    )
    db.add(db_voice)
    db.flush()
    return {
        "voice_id": db_voice.voice_id,
        "provider_id": db_voice.provider_id,
        "display_name": db_voice.display_name,
        "gender": db_voice.gender,
        "language": db_voice.language,
        "accent": db_voice.accent,
        "voice_type": "CLONED",
        "reference_audio_path": db_voice.reference_audio_path,
        "model_version": db_voice.model_version,
        "project_id": db_voice.project_id,
        "clip_start_sec": db_voice.clip_start_sec,
        "clip_end_sec": db_voice.clip_end_sec,
        "created_at": db_voice.created_at.isoformat() if db_voice.created_at else None,
    }


def delete_cloned_voice(db: Session, voice_id: str, *, force: bool = False) -> Dict[str, Any]:
    from app.services.dubbing_mode_service import get_voice_usage_report

    row = db.scalar(select(TTSVoice).where(TTSVoice.voice_id == voice_id))
    if not row:
        raise ValidationError("Không tìm thấy giọng clone để xóa (giọng dựng sẵn không thể xóa).")

    usage = get_voice_usage_report(db, voice_id)
    if usage["in_use"] and not force:
        return {
            "deleted": False,
            "requires_confirmation": True,
            "voice_id": voice_id,
            "usage": usage,
            "message": f"Giọng clone '{row.display_name}' đang được sử dụng ở {usage['usage_count']} vị trí. Vui lòng chọn giọng thay thế hoặc xác nhận xóa cưỡng bức.",
        }

    settings = get_settings()
    dubbing_root = settings.dubbing_dir.resolve()
    for p_str in (row.reference_audio_path, row.latent_path):
        if not p_str:
            continue
        try:
            p = Path(p_str).resolve()
            if p.is_relative_to(dubbing_root) and p.is_file():
                p.unlink(missing_ok=True)
        except Exception:
            pass

    # Revert any speakers mapped to this deleted voice cleanly back to engine default
    fallback_voice = "Hải Đăng" if row.provider_id == "vieneu" else "maichi"
    speakers = db.scalars(select(DubbingSpeaker).where(DubbingSpeaker.voice_id == voice_id)).all()
    for spk in speakers:
        spk.voice_id = fallback_voice
        spk.reference_audio_path = None
        spk.voice_inconsistency_warning = f"Giọng clone '{row.display_name}' đã bị xóa — đã chuyển về mặc định '{fallback_voice}'."

    db.execute(delete(TTSVoice).where(TTSVoice.id == row.id))
    db.flush()
    return {"deleted": True, "voice_id": voice_id, "reassigned_speakers": len(speakers), "usage": usage}


def resolve_voice_execution_params(
    db: Session,
    *,
    provider_id: str,
    voice_id: str,
    project_id: str,
) -> Dict[str, Any]:
    """Resolve preset or project-scoped cloned voice paths & signatures."""
    cloned = db.scalar(select(TTSVoice).where(TTSVoice.voice_id == voice_id))
    if cloned:
        if cloned.project_id and cloned.project_id != project_id and not cloned.allow_global_reuse:
            raise ValidationError(
                f"Giọng clone '{cloned.display_name}' thuộc phạm vi dự án khác và chưa được phép chia sẻ toàn cục."
            )
        return {
            "provider_id": cloned.provider_id,
            "voice_id": cloned.voice_id,
            "voice_type": "CLONED",
            "reference_audio_path": Path(cloned.reference_audio_path) if cloned.reference_audio_path else None,
            "latent_path": Path(cloned.latent_path) if cloned.latent_path else None,
            "model_version": cloned.model_version,
        }
    return {
        "provider_id": provider_id,
        "voice_id": voice_id,
        "voice_type": "PRESET",
        "reference_audio_path": None,
        "latent_path": None,
        "model_version": "",
    }
