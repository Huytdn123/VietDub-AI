from __future__ import annotations

import json
from typing import Any, Dict

from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import ProviderSetting

DEFAULT_PROVIDER_CONFIG: Dict[str, Any] = {
    "gemini_transcription_model": "gemini-3.5-transcribe",
    "gemini_translation_model": "gemini-4-hydrogen",
    "gemini_review_model": "gemini-4-hydrogen",
    "default_provider_mode": "gemini_only",
}

DEFAULT_APP_CONFIG: Dict[str, Any] = {
    "chunk_duration_seconds": 900,
    "overlap_seconds": 10,
    "max_concurrent_jobs": 1,
    "max_chunk_workers": 2,
    "max_upload_mb": 4096,
    "default_translation_style": "natural",
    "ocr_mode": "balanced",
    "ocr_fps": 2.0,
    "ocr_sample_interval_seconds": 0.5,
    "max_concurrent_ocr_jobs": 1,
    "ocr_roi_bottom_ratio": 0.28,
    "subtitle_max_lines": 2,
    "subtitle_max_chars_per_line": 54,
    "subtitle_target_cps_min": 17.0,
    "subtitle_target_cps_max": 20.0,
    "subtitle_min_duration": 1.0,
    "subtitle_max_duration": 7.0,
    "keyboard_shortcuts_enabled": True,
    "keyboard_shortcuts": {
        "play_pause": "Space",
        "seek_back_5s": "ArrowLeft",
        "seek_forward_5s": "ArrowRight",
        "seek_back_1s": "Shift+ArrowLeft",
        "seek_forward_1s": "Shift+ArrowRight",
        "volume_up": "ArrowUp",
        "volume_down": "ArrowDown",
        "save": "Ctrl+S",
        "undo": "Ctrl+Z",
        "redo": "Ctrl+Y",
    },
    "ass_style": {
        "font_name": "Arial",
        "font_size": 40,
        "primary_color": "&H00FFFFFF",
        "secondary_color": "&H0000FFFF",
        "outline_color": "&H00000000",
        "back_color": "&H80000000",
        "background_enabled": False,
        "border_style": 1,
        "outline": 2.0,
        "shadow": 1.0,
        "alignment": 2,
        "margin_v": 28,
        "margin_l": 20,
        "margin_r": 20,
        "line_spacing": 1.25,
        "max_width_percent": 92,
        "bilingual_order": "translated_first",
        "mask_enabled": False,
        "mask_auto_layout": True,
        "mask_auto_size": True,
        "mask_max_width_pct": 94,
        "mask_max_height_pct": 38,
        "mask_min_font_size": 22,
    },
    "local_tts": {
        "default_engine": "vieneu",
        "precision": "int8",
        "resource_profile": "balanced",
        "cpu_threads": 4,
        "concurrency": 1,
        "ram_pause_threshold_mb": 2048,
        "pause_during_heavy_export": True,
        "max_auto_speed": 1.25,
        "models_cache_dir": "",
        "disabled_voice_ids": [
            "Adam bựa",
            "Thiền Tâm Đức",
            "Ngọc Huyền",
            "Minh Đức",
            "Phạm Tuyên",
            "Xuân Vĩnh",
            "Thanh Bình",
            "Ngọc Linh",
            "Đoan Trang",
            "Mỹ Duyên",
            "Quỳnh Anh",
            "Đức Trí",
            "Kim Thanh",
            "Adam",
            "Quốc Tuấn",
        ],
        "voice_curation_v1": True,
        "voice_descriptions": {},
    },
}


def _get_json_setting(db: Session, key: str, defaults: Dict[str, Any], category: str) -> Dict[str, Any]:
    row = db.get(ProviderSetting, key)
    if row is None:
        merged = json.loads(json.dumps(defaults))
        row = ProviderSetting(key=key, category=category, value_json=json.dumps(merged, ensure_ascii=False))
        db.add(row)
        db.flush()
        return merged

    try:
        stored = json.loads(row.value_json)
    except Exception:
        stored = {}
    if not isinstance(stored, dict):
        stored = {}

    merged = json.loads(json.dumps(defaults))
    for k, v in stored.items():
        if k in merged and isinstance(merged[k], dict):
            if isinstance(v, dict):
                merged[k] = {**merged[k], **{sk: sv for sk, sv in v.items() if sv is not None}}
        elif v is not None or k not in merged:
            merged[k] = v
    return merged


def _save_json_setting(db: Session, key: str, category: str, value: Dict[str, Any]) -> Dict[str, Any]:
    row = db.get(ProviderSetting, key)
    payload = json.dumps(value, ensure_ascii=False)
    if row is None:
        row = ProviderSetting(key=key, category=category, value_json=payload)
        db.add(row)
    else:
        row.value_json = payload
    db.flush()
    return value


def get_provider_config(db: Session) -> Dict[str, Any]:
    cfg = _get_json_setting(db, "provider_config", DEFAULT_PROVIDER_CONFIG, "providers")
    clean = {k: cfg[k] for k in DEFAULT_PROVIDER_CONFIG if k in cfg}
    raw_mode = str(clean.get("default_provider_mode") or "gemini_only")
    if raw_mode in {"gemini_high_quality", "gemini_agy_high_quality"}:
        clean["default_provider_mode"] = "gemini_high_quality"
    else:
        clean["default_provider_mode"] = "gemini_only"
    return clean


def update_provider_config(db: Session, updates: Dict[str, Any]) -> Dict[str, Any]:
    current = get_provider_config(db)
    for k, v in updates.items():
        if k in DEFAULT_PROVIDER_CONFIG and v is not None:
            current[k] = v
    return _save_json_setting(db, "provider_config", "providers", current)


def _build_default_app_config() -> Dict[str, Any]:
    env_cfg = get_settings()
    defaults = json.loads(json.dumps(DEFAULT_APP_CONFIG))
    defaults["chunk_duration_seconds"] = env_cfg.default_chunk_seconds
    defaults["overlap_seconds"] = env_cfg.default_overlap_seconds
    defaults["max_concurrent_jobs"] = env_cfg.max_concurrent_jobs
    defaults["max_chunk_workers"] = env_cfg.max_chunk_workers
    defaults["max_upload_mb"] = env_cfg.max_upload_mb
    return defaults


def validate_app_config(cfg: Dict[str, Any]) -> None:
    def _check_num(key: str, label: str, lo: float, hi: float) -> float:
        raw = cfg.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{label} phải là một giá trị số hợp lệ.")
        val = float(raw)
        if val < lo or val > hi:
            raise ValueError(f"{label} phải nằm trong khoảng từ {lo:g} đến {hi:g}.")
        return val

    chunk_dur = _check_num("chunk_duration_seconds", "Thời lượng mỗi chunk (giây)", 60, 3600)
    overlap = _check_num("overlap_seconds", "Độ chồng lấn giữa các chunk (giây)", 0, 60)
    if overlap >= chunk_dur:
        raise ValueError("Độ chồng lấn chunk phải nhỏ hơn thời lượng chunk.")

    _check_num("max_concurrent_jobs", "Số tác vụ chạy song song tối đa", 1, 3)
    _check_num("max_chunk_workers", "Số worker nhận diện đồng thời", 1, 4)
    _check_num("max_upload_mb", "Giới hạn dung lượng tải lên (MB)", 100, 20480)

    from typing import get_args
    from app.schemas import TranslationStyle

    style = str(cfg.get("default_translation_style") or "").strip()
    valid_styles = set(get_args(TranslationStyle))
    if style not in valid_styles:
        raise ValueError("Phong cách dịch mặc định không hợp lệ.")

    if "ocr_mode" in cfg:
        om = str(cfg.get("ocr_mode") or "").strip()
        if om not in {"fast", "balanced", "accurate"}:
            raise ValueError("Chế độ lấy mẫu OCR phải là fast, balanced hoặc accurate.")
    _check_num("ocr_fps", "Tần suất lấy mẫu OCR (FPS)", 0.2, 5.0)
    if "ocr_sample_interval_seconds" in cfg:
        _check_num("ocr_sample_interval_seconds", "Khoảng lấy mẫu OCR (giây/frame)", 0.2, 5.0)
    if "max_concurrent_ocr_jobs" in cfg:
        _check_num("max_concurrent_ocr_jobs", "Số tác vụ OCR chạy đồng thời tối đa", 1, 2)
    _check_num("ocr_roi_bottom_ratio", "Tỷ lệ vùng đáy quét OCR", 0.10, 0.60)

    _check_num("subtitle_max_lines", "Số dòng phụ đề tối đa", 1, 4)
    _check_num("subtitle_max_chars_per_line", "Số ký tự tối đa mỗi dòng", 24, 120)

    cps_min = _check_num("subtitle_target_cps_min", "CPS mục tiêu tối thiểu", 10.0, 25.0)
    cps_max = _check_num("subtitle_target_cps_max", "CPS mục tiêu tối đa", 14.0, 35.0)
    if cps_min > cps_max:
        raise ValueError("CPS tối thiểu không được lớn hơn CPS tối đa.")

    min_dur = _check_num("subtitle_min_duration", "Thời lượng hiển thị tối thiểu (giây)", 0.4, 3.0)
    max_dur = _check_num("subtitle_max_duration", "Thời lượng hiển thị tối đa (giây)", 3.0, 15.0)
    if min_dur > max_dur:
        raise ValueError("Thời lượng tối thiểu không được lớn hơn thời lượng tối đa.")

    ass_style = cfg.get("ass_style")
    if not isinstance(ass_style, dict):
        raise ValueError("Cấu hình ASS mặc định không hợp lệ.")
    font_name = str(ass_style.get("font_name") or "").strip()
    if not font_name:
        raise ValueError("Tên font ASS mặc định không được để trống.")
    raw_font_size = ass_style.get("font_size")
    if isinstance(raw_font_size, bool) or not isinstance(raw_font_size, (int, float)):
        raise ValueError("Cỡ chữ ASS mặc định phải là một số hợp lệ.")
    if float(raw_font_size) < 10 or float(raw_font_size) > 96:
        raise ValueError("Cỡ chữ ASS mặc định phải nằm trong khoảng từ 10 đến 96.")
    if "max_width_percent" in ass_style and ass_style["max_width_percent"] is not None:
        mwp = float(ass_style["max_width_percent"])
        if mwp < 35 or mwp > 100:
            raise ValueError("Độ rộng ngắt dòng phụ đề (%) phải từ 35 đến 100.")
    if "margin_v" in ass_style and ass_style["margin_v"] is not None:
        mv = float(ass_style["margin_v"])
        if mv < 0 or mv > 300:
            raise ValueError("Khoảng cách lề dưới ASS (MarginV) phải từ 0 đến 300.")

    shortcuts = cfg.get("keyboard_shortcuts")
    if shortcuts is not None:
        if not isinstance(shortcuts, dict):
            raise ValueError("Cấu hình phím tắt phải là dạng từ điển.")
        seen: Dict[str, str] = {}
        for action, combo in shortcuts.items():
            if not isinstance(combo, str) or not combo.strip():
                raise ValueError(f"Phím tắt cho thao tác '{action}' không được để trống.")
            norm = "+".join(part.strip().lower() for part in combo.split("+") if part.strip())
            if not norm:
                raise ValueError(f"Phím tắt cho thao tác '{action}' không hợp lệ.")
            prev_action = seen.get(norm)
            if prev_action is not None and prev_action != action:
                raise ValueError(f"Phím tắt '{combo.strip()}' bị trùng lặp giữa '{prev_action}' và '{action}'.")
            seen[norm] = action

    local_tts = cfg.get("local_tts")
    if local_tts is not None:
        if not isinstance(local_tts, dict):
            raise ValueError("Cấu hình Local TTS phải là dạng từ điển.")
        eng = str(local_tts.get("default_engine") or "vieneu")
        if eng != "vieneu":
            raise ValueError("Engine Local TTS mặc định phải là 'vieneu'.")
        prec = str(local_tts.get("precision") or "int8")
        if prec not in {"int8", "fp32"}:
            raise ValueError("Độ chính xác Local TTS phải là 'int8' hoặc 'fp32'.")
        prof = str(local_tts.get("resource_profile") or "balanced")
        if prof not in {"eco", "balanced", "performance"}:
            raise ValueError("Resource profile phải là eco, balanced hoặc performance.")
        threads = int(local_tts.get("cpu_threads") or 4)
        if threads < 1 or threads > 16:
            raise ValueError("Số CPU threads Local TTS phải từ 1 đến 16.")
        max_spd = float(local_tts.get("max_auto_speed") or 1.25)
        if max_spd < 1.0 or max_spd > 1.5:
            raise ValueError("Giới hạn tăng tốc tự động phải từ 1.0x đến 1.5x.")


def get_app_config(db: Session) -> Dict[str, Any]:
    defaults = _build_default_app_config()
    return _get_json_setting(db, "app_config", defaults, "general")


def update_app_config(db: Session, updates: Dict[str, Any]) -> Dict[str, Any]:
    current = get_app_config(db)
    for k, v in updates.items():
        if k in DEFAULT_APP_CONFIG and v is not None:
            if k in ("ass_style", "keyboard_shortcuts", "local_tts") and isinstance(v, dict):
                current[k] = {
                    **current.get(k, {}),
                    **{sk: sv for sk, sv in v.items() if sv is not None},
                }
            else:
                current[k] = v
    if "ocr_sample_interval_seconds" in updates and "ocr_fps" not in updates and updates["ocr_sample_interval_seconds"] is not None:
        current["ocr_fps"] = round(min(5.0, max(0.2, 1.0 / float(current["ocr_sample_interval_seconds"]))), 3)
    elif "ocr_fps" in updates and "ocr_sample_interval_seconds" not in updates and updates["ocr_fps"] is not None:
        current["ocr_sample_interval_seconds"] = round(min(5.0, max(0.2, 1.0 / float(current["ocr_fps"]))), 3)
    validate_app_config(current)
    return _save_json_setting(db, "app_config", "general", current)


def reset_app_config(db: Session) -> Dict[str, Any]:
    defaults = _build_default_app_config()
    validate_app_config(defaults)
    return _save_json_setting(db, "app_config", "general", defaults)
