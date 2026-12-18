from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from app.media.adaptive_mask import (
    build_ass_vector_rect,
    compute_adaptive_mask_layout,
    infer_neighbor_ocr_fallbacks,
    sanitize_ocr_bbox_for_cue,
    wrap_block,
)


@dataclass
class SubtitleCue:
    start_seconds: float
    end_seconds: float
    original_text: str
    translated_text: str = ""
    speaker_id: Optional[str] = None
    confidence: Optional[float] = None
    region_id: str = "default"
    bbox: Optional[Dict[str, float]] = None
    style_override: Optional[Dict[str, Any]] = None


_SRT_TIME_RE = re.compile(
    r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})"
)
_VTT_TIME_RE = re.compile(
    r"(?:(\d{1,3}):)?(\d{2}):(\d{2})\.(\d{1,3})\s*-->\s*(?:(\d{1,3}):)?(\d{2}):(\d{2})\.(\d{1,3})"
)
_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_VTT_VOICE_RE = re.compile(r"<v\s+([^>]+)>")


def _hms_to_seconds(h: int, m: int, s: int, ms: int) -> float:
    return round(h * 3600 + m * 60 + s + ms / 1000.0, 3)


def _pad_ms(raw_ms: str) -> int:
    if len(raw_ms) == 1:
        return int(raw_ms) * 100
    if len(raw_ms) == 2:
        return int(raw_ms) * 10
    return int(raw_ms[:3])


def format_timestamp_srt(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    s = total_sec % 60
    total_min = total_sec // 60
    m = total_min % 60
    h = total_min // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    return format_timestamp_srt(seconds).replace(",", ".")


def format_timestamp_ass(seconds: float) -> str:
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_sec = total_cs // 100
    s = total_sec % 60
    total_min = total_sec // 60
    m = total_min % 60
    h = total_min // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _parse_ass_time(raw: str) -> float:
    parts = raw.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid ASS timestamp: {raw}")
    h = int(parts[0])
    m = int(parts[1])
    sec_parts = parts[2].split(".")
    s = int(sec_parts[0])
    cs = int((sec_parts[1] + "00")[:2]) if len(sec_parts) > 1 else 0
    return round(h * 3600 + m * 60 + s + cs / 100.0, 3)


def read_text_with_encoding_fallback(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1258", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_srt(content: str) -> List[SubtitleCue]:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n\s*\n", normalized.strip())
    cues: List[SubtitleCue] = []
    for block in blocks:
        lines = [line for line in block.split("\n") if line.strip() != ""]
        if not lines:
            continue
        time_line_idx = 0
        if "-->" not in lines[0] and len(lines) > 1 and "-->" in lines[1]:
            time_line_idx = 1
        match = _SRT_TIME_RE.search(lines[time_line_idx])
        if not match:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = match.groups()
        start = _hms_to_seconds(int(h1), int(m1), int(s1), _pad_ms(ms1))
        end = _hms_to_seconds(int(h2), int(m2), int(s2), _pad_ms(ms2))
        if end <= start:
            end = round(start + 0.5, 3)
        text = "\n".join(lines[time_line_idx + 1 :]).strip()
        text = _HTML_TAG_RE.sub("", text).strip()
        if text:
            cues.append(SubtitleCue(start_seconds=start, end_seconds=end, original_text=text))
    return cues


def parse_vtt(content: str) -> List[SubtitleCue]:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n\s*\n", normalized.strip())
    cues: List[SubtitleCue] = []
    for block in blocks:
        lines = [line for line in block.split("\n") if line.strip() != ""]
        if not lines:
            continue
        first = lines[0].strip().upper()
        if first.startswith("WEBVTT") or first.startswith("NOTE") or first.startswith("STYLE") or first.startswith("REGION"):
            continue
        time_idx = 0
        if "-->" not in lines[0] and len(lines) > 1 and "-->" in lines[1]:
            time_idx = 1
        match = _VTT_TIME_RE.search(lines[time_idx])
        if not match:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = match.groups()
        start = _hms_to_seconds(int(h1 or 0), int(m1), int(s1), _pad_ms(ms1))
        end = _hms_to_seconds(int(h2 or 0), int(m2), int(s2), _pad_ms(ms2))
        if end <= start:
            end = round(start + 0.5, 3)
        raw_text = "\n".join(lines[time_idx + 1 :]).strip()
        speaker_match = _VTT_VOICE_RE.search(raw_text)
        speaker = speaker_match.group(1).strip() if speaker_match else None
        text = _HTML_TAG_RE.sub("", raw_text).strip()
        if text:
            cues.append(
                SubtitleCue(
                    start_seconds=start,
                    end_seconds=end,
                    original_text=text,
                    speaker_id=speaker,
                )
            )
    return cues


def parse_ass(content: str) -> List[SubtitleCue]:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    in_events = False
    format_fields: List[str] = ["Layer", "Start", "End", "Style", "Name", "MarginL", "MarginR", "MarginV", "Effect", "Text"]
    cues: List[SubtitleCue] = []

    for line in normalized.split("\n"):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_events = stripped.lower() == "[events]"
            continue
        if not in_events:
            continue
        if stripped.lower().startswith("format:"):
            cols = [c.strip() for c in stripped[7:].split(",")]
            if cols:
                format_fields = cols
            continue
        if stripped.lower().startswith("dialogue:"):
            payload = stripped[9:].lstrip()
            parts = payload.split(",", maxsplit=len(format_fields) - 1)
            if len(parts) < len(format_fields):
                continue
            row = {format_fields[i].lower(): parts[i] for i in range(len(format_fields))}
            try:
                start = _parse_ass_time(row.get("start", "0:00:00.00"))
                end = _parse_ass_time(row.get("end", "0:00:00.50"))
            except ValueError:
                continue
            if end <= start:
                end = round(start + 0.5, 3)
            raw_text = row.get("text", "")
            text = _ASS_TAG_RE.sub("", raw_text)
            text = text.replace(r"\N", "\n").replace(r"\n", "\n").replace(r"\h", " ").strip()
            speaker = row.get("name", "").strip() or None
            if text:
                cues.append(
                    SubtitleCue(
                        start_seconds=start,
                        end_seconds=end,
                        original_text=text,
                        speaker_id=speaker,
                    )
                )
    return cues


def parse_subtitle_file(path: Path) -> List[SubtitleCue]:
    content = read_text_with_encoding_fallback(path)
    ext = path.suffix.lower()
    if ext == ".vtt" or content.lstrip().upper().startswith("WEBVTT"):
        return parse_vtt(content)
    if ext in {".ass", ".ssa"} or "[events]" in content.lower():
        return parse_ass(content)
    return parse_srt(content)


_VI_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ"
    r"àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
    r"ÀÁẢÃẠẰẮẲẴẶẦẤẨẪẬÈÉẺẼẸỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌỒỐỔỖỘỜỚỞỠỢÙÚỦŨỤỪỨỬỮỰỲÝỶỸỴ]"
)


def has_vietnamese_diacritics(text: str) -> bool:
    return bool(_VI_DIACRITIC_RE.search(text or ""))


def split_bilingual_cue_text(text: str) -> Optional[tuple[str, str]]:
    """Split a multi-line bilingual cue into (original_text, translated_text) if one block is Vietnamese and the other is non-Vietnamese."""
    lines = [ln.strip() for ln in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    if len(lines) < 2:
        return None
    flags = [has_vietnamese_diacritics(ln) for ln in lines]
    if not (any(flags) and not all(flags)):
        return None

    # Contiguous original_first: non-Vietnamese lines followed by Vietnamese lines
    first_vi = flags.index(True)
    if all(not f for f in flags[:first_vi]) and all(flags[first_vi:]):
        return ("\n".join(lines[:first_vi]), "\n".join(lines[first_vi:]))

    # Contiguous translated_first: Vietnamese lines followed by non-Vietnamese lines
    first_non_vi = flags.index(False)
    if all(flags[:first_non_vi]) and all(not f for f in flags[first_non_vi:]):
        return ("\n".join(lines[first_non_vi:]), "\n".join(lines[:first_non_vi]))

    # Interleaved fallback
    orig_lines = [ln for ln, is_vi in zip(lines, flags) if not is_vi]
    vi_lines = [ln for ln, is_vi in zip(lines, flags) if is_vi]
    if orig_lines and vi_lines:
        return ("\n".join(orig_lines), "\n".join(vi_lines))
    return None


def detect_imported_subtitle_kind(cues: List[SubtitleCue]) -> str:
    """Detect whether imported cues are 'bilingual', 'vietnamese', or 'original'."""
    non_empty = [c for c in cues if (c.original_text or "").strip()]
    if not non_empty:
        return "original"
    bilingual_hits = sum(1 for c in non_empty if split_bilingual_cue_text(c.original_text) is not None)
    if bilingual_hits >= max(1, int(len(non_empty) * 0.4)):
        return "bilingual"
    vi_hits = sum(1 for c in non_empty if has_vietnamese_diacritics(c.original_text))
    if vi_hits >= max(1, int(len(non_empty) * 0.5)):
        return "vietnamese"
    return "original"


def _select_segment_text(seg: Any, content_mode: str, bilingual_order: str = "translated_first") -> str:
    orig = (getattr(seg, "original_text", "") or "").strip()
    trans = (getattr(seg, "translated_text", "") or "").strip()
    if content_mode == "original":
        return orig or trans
    if content_mode == "vietnamese":
        return trans or orig
    if content_mode == "bilingual":
        if trans and orig and trans != orig:
            if bilingual_order == "original_first":
                return f"{orig}\n{trans}"
            return f"{trans}\n{orig}"
        return trans or orig
    return trans or orig


def format_srt(
    segments: Iterable[Any],
    content_mode: str = "vietnamese",
    bilingual_order: str = "translated_first",
) -> str:
    lines: List[str] = []
    idx = 1
    for seg in segments:
        text = _select_segment_text(seg, content_mode, bilingual_order=bilingual_order)
        if not text:
            continue
        start = max(0.0, float(seg.start_seconds))
        end = max(start + 0.05, float(seg.end_seconds))
        lines.append(f"{idx}")
        lines.append(f"{format_timestamp_srt(start)} --> {format_timestamp_srt(end)}")
        lines.append(text)
        lines.append("")
        idx += 1
    return "\n".join(lines).strip() + ("\n" if lines else "")


def format_vtt(
    segments: Iterable[Any],
    content_mode: str = "vietnamese",
    bilingual_order: str = "translated_first",
) -> str:
    lines: List[str] = ["WEBVTT", ""]
    for i, seg in enumerate(segments, start=1):
        text = _select_segment_text(seg, content_mode, bilingual_order=bilingual_order)
        if not text:
            continue
        start = max(0.0, float(seg.start_seconds))
        end = max(start + 0.05, float(seg.end_seconds))
        lines.append(f"{i}")
        lines.append(f"{format_timestamp_vtt(start)} --> {format_timestamp_vtt(end)}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def _escape_ass_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\N")


def _apply_ass_opacity(ass_color: str, opacity: Optional[float]) -> str:
    """Convert opacity (0.0 transparent .. 1.0 opaque) into ASS &HAABBGGRR."""
    raw = str(ass_color or "&H80000000").strip().upper()
    if raw.startswith("&H") and len(raw) == 10:
        bgr = raw[4:]
    elif raw.startswith("#") and len(raw) == 7:
        bgr = raw[5:7] + raw[3:5] + raw[1:3]
    else:
        return raw
    if opacity is None:
        return f"&H{raw[2:4]}{bgr}" if raw.startswith("&H") and len(raw) == 10 else f"&H00{bgr}"
    clamped = max(0.0, min(1.0, float(opacity)))
    alpha_byte = int(round((1.0 - clamped) * 255.0))
    return f"&H{alpha_byte:02X}{bgr}"


_VI_UNIQUE_CHARS = set("ăâđêôơưĂÂĐÊÔƠƯ")
_VI_TONED_VOWELS = set(
    "áàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
    "ÁÀẢÃẠẤẦẨẪẬẮẰẲẴẶÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ"
)


def is_vietnamese_language_code(lang: Optional[str]) -> bool:
    code = (lang or "").strip().lower()
    return code in {"vi", "vie", "vi-vn", "vietnamese"} or code.startswith("vi-")


def is_vietnamese_text_sample(texts: Iterable[str]) -> bool:
    lines = [str(t or "").strip() for t in texts if str(t or "").strip()]
    if not lines:
        return False
    vi_lines = 0
    unique_hits = 0
    toned_hits = 0
    for ln in lines[:30]:
        u = sum(1 for ch in ln if ch in _VI_UNIQUE_CHARS)
        tv = sum(1 for ch in ln if ch in _VI_TONED_VOWELS)
        unique_hits += u
        toned_hits += tv
        if u >= 1 or tv >= 2:
            vi_lines += 1
    if unique_hits >= 2:
        return True
    return toned_hits >= 4 and (vi_lines / len(lines[:30])) >= 0.35


def is_vietnamese_track(track: Dict[str, Any], sample_texts: Optional[Iterable[str]] = None) -> bool:
    if is_vietnamese_language_code(track.get("language")):
        return True
    title = (track.get("title") or "").strip().lower()
    if "tiếng việt" in title or "tieng viet" in title or "vietnamese" in title:
        return True
    samples = list(sample_texts or [])
    if not samples and track.get("sample_text"):
        samples = [str(track.get("sample_text"))]
    return is_vietnamese_text_sample(samples)


def to_iso639_2_lang(lang: Optional[str]) -> str:
    code = (lang or "").strip().lower()
    mapping = {
        "zh": "zho", "zh-cn": "zho", "zh-tw": "zho", "chi": "zho", "zho": "zho",
        "en": "eng", "eng": "eng",
        "vi": "vie", "vie": "vie", "vi-vn": "vie",
        "ja": "jpn", "jp": "jpn", "jpn": "jpn",
        "ko": "kor", "kr": "kor", "kor": "kor",
        "fr": "fra", "fre": "fra", "fra": "fra",
        "de": "deu", "ger": "deu", "deu": "deu",
        "es": "spa", "spa": "spa",
        "th": "tha", "tha": "tha",
    }
    if code in mapping:
        return mapping[code]
    if len(code) == 3 and code.isalpha():
        return code
    return "und"


def extract_tight_ocr_roi_fallback(media: Any) -> Optional[Dict[str, float]]:
    """Return a tight subtitle-band ROI box (h <= 0.18, area <= 0.14) from media OCR probe as fallback."""
    if media is None:
        return None
    raw = getattr(media, "ocr_probe_json", None)
    if not raw:
        return None
    try:
        probe = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return None
    if not isinstance(probe, dict):
        return None
    candidates: List[Any] = []
    for key in ("detected_roi_boxes", "custom_roi_boxes"):
        vals = probe.get(key)
        if isinstance(vals, list):
            candidates.extend(vals)
    if probe.get("custom_roi_box"):
        candidates.append(probe.get("custom_roi_box"))
    valid: List[Dict[str, float]] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        try:
            x = float(item.get("x", 0.0))
            y = float(item.get("y", 0.0))
            w = float(item.get("w", 0.0))
            h = float(item.get("h", 0.0))
        except Exception:
            continue
        if 0.02 <= h <= 0.18 and w >= 0.08 and (w * h) <= 0.14 and 0.0 <= x <= 0.98 and 0.0 <= y <= 0.98:
            valid.append({"x": round(x, 4), "y": round(y, 4), "w": round(min(1.0 - x, w), 4), "h": round(min(1.0 - y, h), 4)})
    if not valid:
        return None
    # Prefer tighter lower-band ROI when multiple exist
    valid.sort(key=lambda b: (-b["y"], b["h"]))
    return valid[0]


def format_ass(
    segments: Iterable[Any],
    content_mode: str = "vietnamese",
    style_config: Optional[Dict[str, Any]] = None,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    bilingual_order: Optional[str] = None,
    fallback_ocr_bbox: Optional[Dict[str, float]] = None,
) -> str:
    st = style_config or {}
    scale_y = max(0.15, float(play_res_y) / 480.0)
    font_name = str(st.get("font_name", "Arial"))
    font_size = int(st.get("font_size", 40))
    # Match CSS em-box size in libass (Windows GDI tmHeight/em ~ 1.117)
    ass_em_factor = 1.117
    css_font = font_size * scale_y * 0.72
    scaled_font = max(10, int(round(css_font * ass_em_factor)))
    bold_flag = -1 if bool(st.get("bold", False)) else 0
    italic_flag = -1 if bool(st.get("italic", False)) else 0

    primary = str(st.get("primary_color", "&H00FFFFFF"))
    secondary = str(st.get("secondary_color", "&H0000FFFF"))
    outline_col = str(st.get("outline_color", "&H00000000"))

    raw_bg_enabled = st.get("background_enabled")
    border_style = int(st.get("border_style", 1))
    if raw_bg_enabled is True:
        border_style = 3
    elif raw_bg_enabled is False and "border_style" not in st:
        border_style = 1

    bg_opacity = st.get("bg_opacity")
    back_col = _apply_ass_opacity(str(st.get("back_color", "&H80000000")), bg_opacity if bg_opacity is not None else None)
    outline = float(st.get("outline", 2.0))
    shadow = float(st.get("shadow", 1.0))
    bg_padding_y = float(st.get("bg_padding_y", 6.0))
    scaled_outline = round(outline * scale_y, 2) if outline > 0 else 0.0
    scaled_shadow = round(shadow * scale_y, 2) if shadow > 0 else 0.0

    # In libass BorderStyle=3, OutlineColour controls box fill+alpha and Outline controls box padding!
    if border_style == 3:
        eff_outline_col = back_col
        eff_back_col = "&H80000000" if shadow > 0 else "&HFF000000"
        eff_outline = max(2.0, round(bg_padding_y * scale_y, 1))
    else:
        eff_outline_col = outline_col
        eff_back_col = back_col
        eff_outline = scaled_outline

    alignment = int(st.get("alignment", 2))
    raw_margin_v = float(st.get("margin_v", 28)) * scale_y
    line_spacing = float(st.get("line_spacing", 1.25))
    if int(border_style) == 3:
        margin_v = max(2, int(round(raw_margin_v)))
    else:
        # Match CSS line-box half-leading + outline extension so visual text baseline aligns with VideoSubtitlePreview
        css_half_leading = max(0.0, (line_spacing - 1.12) * 0.5 * css_font)
        margin_v = max(2, int(round(raw_margin_v + css_half_leading + scaled_outline)))
    base_margin_l = max(2, int(round(float(st.get("margin_l", 20)) * scale_y)))
    base_margin_r = max(2, int(round(float(st.get("margin_r", 20)) * scale_y)))
    max_width_pct = int(st.get("max_width_percent", 92))
    width_pad = int(round(play_res_x * max(0, 100 - max(35, min(100, max_width_pct))) / 200.0))
    if alignment in {2, 5, 8}:
        margin_l = max(base_margin_l, width_pad)
        margin_r = max(base_margin_r, width_pad)
    elif alignment in {1, 4, 7}:
        margin_l = base_margin_l
        margin_r = max(base_margin_r, width_pad * 2)
    else:
        margin_l = max(base_margin_l, width_pad * 2)
        margin_r = base_margin_r

    sec_primary = str(st.get("secondary_text_color") or "&H00D0D8E8")
    sec_opacity = st.get("secondary_bg_opacity")
    sec_back = _apply_ass_opacity(
        str(st.get("secondary_back_color") or st.get("back_color") or "&H99000000"),
        sec_opacity if sec_opacity is not None else bg_opacity,
    )
    if border_style == 3:
        sec_outline_col = sec_back if bool(st.get("bilingual_separate_bg", True)) else eff_outline_col
        sec_back_col = eff_back_col
        sec_outline = eff_outline
    else:
        sec_outline_col = outline_col
        sec_back_col = eff_back_col
        sec_outline = max(1.0, round(scaled_outline * 0.8, 2)) if scaled_outline > 0 else 0.0

    resolved_order = bilingual_order or str(st.get("bilingual_order") or "translated_first")
    raw_pos_x = st.get("pos_x")
    raw_pos_y = st.get("pos_y")
    pos_tag = ""
    if raw_pos_x is not None and raw_pos_y is not None:
        try:
            px = max(0.05, min(0.95, float(raw_pos_x)))
            py = max(0.04, min(0.98, float(raw_pos_y)))
            ass_x = int(round(px * play_res_x))
            pos_an = 8 if alignment >= 7 else (5 if alignment >= 4 else 2)
            raw_ass_y = py * play_res_y
            if int(border_style) != 3:
                css_half_leading = max(0.0, (line_spacing - 1.12) * 0.5 * css_font)
                if pos_an == 2:
                    raw_ass_y -= css_half_leading + scaled_outline
                elif pos_an == 8:
                    raw_ass_y += css_half_leading + scaled_outline
            ass_y = max(2, min(play_res_y - 2, int(round(raw_ass_y))))
            pos_tag = rf"{{\an{pos_an}\pos({ass_x},{ass_y})}}"
        except (TypeError, ValueError):
            pos_tag = ""

    def _ass_color_to_1c_and_1a(ass_col: str) -> tuple[str, str]:
        raw = str(ass_col or "&H33000000").strip().upper()
        if raw.startswith("&H") and len(raw) == 10:
            return f"&H{raw[4:]}&", f"&H{raw[2:4]}&"
        return "&H000000&", "&H33&"

    header = [
        "[Script Info]",
        "; Script generated by VietDub AI",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,{font_name},{scaled_font},{primary},{secondary},{eff_outline_col},{eff_back_col},"
        f"{bold_flag},{italic_flag},0,0,100,100,0,0,{border_style},{eff_outline},{scaled_shadow},{alignment},{margin_l},{margin_r},{margin_v},1",
        f"Style: BilingualSecondary,{font_name},{max(10, int(round(scaled_font * 0.82)))},{sec_primary},{secondary},"
        f"{sec_outline_col},{sec_back_col},{bold_flag},{italic_flag},0,0,100,100,0,0,{border_style},{sec_outline},{scaled_shadow},{alignment},"
        f"{margin_l},{margin_r},{margin_v},1",
        f"Style: MaskText,{font_name},{scaled_font},{primary},{secondary},{outline_col},&H00000000,"
        f"{bold_flag},{italic_flag},0,0,100,100,0,0,1,{max(0.5, scaled_outline) if outline > 0 else 0.0},{scaled_shadow},5,10,10,10,1",
        "Style: MaskBox,Arial,14,&H00000000,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    def _read_seg_json_dict(obj: Any, attr_dict: str, attr_json: str) -> Optional[Dict[str, Any]]:
        val = getattr(obj, attr_dict, None)
        if isinstance(val, dict):
            return val
        raw_j = getattr(obj, attr_json, None)
        if isinstance(raw_j, str) and raw_j.strip():
            try:
                parsed = json.loads(raw_j)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return None
        return None

    segs_list = list(segments)
    neighbor_fallbacks = infer_neighbor_ocr_fallbacks(segs_list)

    events: List[str] = []
    for seg_idx, seg in enumerate(segs_list):
        start = max(0.0, float(seg.start_seconds))
        end = max(start + 0.05, float(seg.end_seconds))
        speaker = (getattr(seg, "speaker_id", None) or "").replace(",", " ")
        orig = (getattr(seg, "original_text", "") or "").strip()
        trans = (getattr(seg, "translated_text", "") or "").strip()

        seg_override = _read_seg_json_dict(seg, "style_override", "style_override_json")
        seg_bbox = _read_seg_json_dict(seg, "bbox", "bbox_json")
        eff_bbox = sanitize_ocr_bbox_for_cue(
            seg_bbox,
            orig or trans,
            neighbor_fallbacks.get(seg_idx, fallback_ocr_bbox),
        )
        seg_conf = getattr(seg, "confidence", None)
        explicit_seg_mask = isinstance(seg_override, dict) and seg_override.get("mask_enabled") is True
        eff_st = {**st, **seg_override} if seg_override else st
        low_conf_no_evidence = (
            seg_conf is not None
            and float(seg_conf) < 0.55
            and not explicit_seg_mask
        ) or (
            isinstance(seg_bbox, dict)
            and (float(seg_bbox.get("w", 0)) < 0.02 or float(seg_bbox.get("h", 0)) < 0.01)
            and not explicit_seg_mask
        )
        seg_mask_enabled = bool(eff_st.get("mask_enabled", False)) and not low_conf_no_evidence

        if seg_mask_enabled:
            if content_mode == "bilingual" and trans and orig and trans != orig:
                p_txt = orig if resolved_order == "original_first" else trans
                s_txt = trans if resolved_order == "original_first" else orig
                p_is_sec = resolved_order == "original_first"
            else:
                p_txt = _select_segment_text(seg, content_mode, bilingual_order=resolved_order)
                s_txt = ""
                p_is_sec = False
            if not p_txt:
                continue

            seg_back_col = _apply_ass_opacity(
                str(eff_st.get("back_color") or st.get("back_color") or "&H33000000"),
                eff_st.get("bg_opacity") if eff_st.get("bg_opacity") is not None else bg_opacity,
            )
            eff_st_calc = {**eff_st, "back_color": seg_back_col}
            layout = compute_adaptive_mask_layout(
                primary_text=p_txt,
                secondary_text=s_txt,
                style_config=eff_st_calc,
                play_res_x=play_res_x,
                play_res_y=play_res_y,
                ocr_bbox=eff_bbox,
            )
            c1, a1 = _ass_color_to_1c_and_1a(seg_back_col)
            vec_cmd = build_ass_vector_rect(layout.box_w, layout.box_h, layout.radius_px)
            t_start = format_timestamp_ass(start)
            t_end = format_timestamp_ass(end)
            events.append(
                f"Dialogue: 0,{t_start},{t_end},MaskBox,{speaker},0,0,0,,{{\\an7\\pos({layout.box_x},{layout.box_y})\\1c{c1}\\1a{a1}\\bord0\\shad0\\p1}}{vec_cmd}{{\\p0}}"
            )

            p_lines = layout.lines[: layout.primary_line_count]
            s_lines = layout.lines[layout.primary_line_count :]
            p_ass = _escape_ass_text("\n".join(p_lines))
            s_ass = _escape_ass_text("\n".join(s_lines)) if s_lines else ""
            mask_p_fs = max(12, int(round(layout.font_px * ass_em_factor)))
            mask_s_fs = max(10, int(round(layout.secondary_font_px * ass_em_factor)))
            txt_override = rf"{{\an{layout.ass_alignment}\pos({layout.text_x},{layout.text_y})\fs{mask_p_fs}\q2}}"
            if s_ass:
                if p_is_sec:
                    body = (
                        rf"{{\rBilingualSecondary\fs{mask_s_fs}}}"
                        + p_ass
                        + rf"\N{{\rMaskText\fs{mask_p_fs}}}"
                        + s_ass
                    )
                else:
                    body = (
                        p_ass
                        + rf"\N{{\rBilingualSecondary\fs{mask_s_fs}}}"
                        + s_ass
                    )
            else:
                body = p_ass
            events.append(
                f"Dialogue: 1,{t_start},{t_end},MaskText,{speaker},0,0,0,,{txt_override}{body}"
            )
            continue

        layout = compute_adaptive_mask_layout(
            primary_text=(
                (orig or trans) if content_mode == "bilingual" and resolved_order == "original_first" and trans and orig and trans != orig
                else (_select_segment_text(seg, content_mode, bilingual_order=resolved_order) if content_mode != "bilingual" else (trans or orig))
            ),
            secondary_text=(
                (trans if resolved_order == "original_first" else orig)
                if (content_mode == "bilingual" and trans and orig and trans != orig)
                else ""
            ),
            style_config={**eff_st, "mask_enabled": False},
            play_res_x=play_res_x,
            play_res_y=play_res_y,
        )
        if not layout.lines:
            continue

        p_lines = layout.lines[: layout.primary_line_count]
        s_lines = layout.lines[layout.primary_line_count :]
        eff_p_fs = max(10, int(round(layout.font_px * ass_em_factor)))
        eff_s_fs = max(10, int(round(layout.secondary_font_px * ass_em_factor)))
        shrunk = layout.font_px < css_font * 0.96
        fs_override = rf"{{\fs{eff_p_fs}}}" if shrunk else ""

        if content_mode == "bilingual" and trans and orig and trans != orig and s_lines:
            orig_wrapped = "\n".join(p_lines if resolved_order == "original_first" else s_lines)
            trans_wrapped = "\n".join(s_lines if resolved_order == "original_first" else p_lines)
            sec_override = rf"{{\rBilingualSecondary\fs{eff_s_fs}}}" if shrunk else r"{\rBilingualSecondary}"
            pri_override = rf"{{\rDefault\fs{eff_p_fs}}}" if shrunk else r"{\rDefault}"
            if resolved_order == "original_first":
                ass_text = sec_override + _escape_ass_text(orig_wrapped) + r"\N" + pri_override + _escape_ass_text(trans_wrapped)
            else:
                ass_text = fs_override + _escape_ass_text(trans_wrapped) + r"\N" + sec_override + _escape_ass_text(orig_wrapped)
        else:
            raw_joined = "\n".join(p_lines)
            if not raw_joined:
                continue
            ass_text = fs_override + _escape_ass_text(raw_joined)

        if pos_tag:
            ass_text = pos_tag + ass_text

        ev_ml = ev_mr = "0"
        if layout.expanded_horizontally:
            safe_ev_margin = str(max(8, int(round(play_res_x * 0.02))))
            ev_ml = safe_ev_margin
            ev_mr = safe_ev_margin

        events.append(
            f"Dialogue: 0,{format_timestamp_ass(start)},{format_timestamp_ass(end)},Default,{speaker},{ev_ml},{ev_mr},0,,{ass_text}"
        )

    return "\n".join(header + events) + "\n"
