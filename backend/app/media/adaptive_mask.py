from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class AdaptiveMaskLayout:
    lines: List[str]
    primary_line_count: int
    secondary_line_count: int
    font_px: int
    secondary_font_px: int
    box_x: int
    box_y: int
    box_w: int
    box_h: int
    text_x: int
    text_y: int
    ass_alignment: int
    radius_px: int
    mask_color_ass: str
    max_box_w: int = 0
    expanded_horizontally: bool = False


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_text_width_px(text: str, font_px: float, bold_factor: float = 1.0) -> float:
    if not text:
        return 0.0
    total = 0.0
    for ch in text:
        if _is_cjk_char(ch):
            total += font_px * 1.04
        elif ch in "iIl1jtrf.,;:'!|[]()":
            total += font_px * 0.30
        elif ch == " ":
            total += font_px * 0.28
        elif ch in "mwMW@#%&":
            total += font_px * 0.82
        elif ch.isupper():
            total += font_px * 0.65
        else:
            total += font_px * 0.54
    return total * bold_factor


def wrap_paragraph_balanced(paragraph: str, font_px: float, max_text_w: float, bold_factor: float = 1.0) -> List[str]:
    clean = " ".join((paragraph or "").split())
    if not clean:
        return []
    if estimate_text_width_px(clean, font_px, bold_factor) <= max_text_w:
        return [clean]

    words = clean.split(" ")
    if len(words) <= 1:
        # CJK or long unspaced string: split by characters proportionally
        out: List[str] = []
        buf = ""
        for ch in clean:
            cand = buf + ch
            if buf and estimate_text_width_px(cand, font_px, bold_factor) > max_text_w:
                out.append(buf)
                buf = ch
            else:
                buf = cand
        if buf:
            out.append(buf)
        return out

    # Compute balanced ~50/50 split when wrapping into 2 lines so both lines look centered and proportional
    total_w = estimate_text_width_px(clean, font_px, bold_factor)
    if total_w <= max_text_w * 1.85:
        best: Optional[List[str]] = None
        best_score = float("inf")
        for i in range(1, len(words)):
            l1 = " ".join(words[:i])
            l2 = " ".join(words[i:])
            w1 = estimate_text_width_px(l1, font_px, bold_factor)
            w2 = estimate_text_width_px(l2, font_px, bold_factor)
            if w1 <= max_text_w and w2 <= max_text_w:
                score = abs(w1 - w2) + (max_text_w * 0.04 if w1 > w2 * 1.12 else 0.0)
                if score < best_score:
                    best_score = score
                    best = [l1, l2]
        if best is not None:
            return best

    est_lines = max(2, int(math.ceil(total_w / max(1.0, max_text_w))))
    target_w = max_text_w if est_lines > 2 else min(max_text_w, max(total_w / 1.95, max_text_w * 0.6))

    lines: List[str] = []
    cur_words: List[str] = []
    for word in words:
        cand = " ".join(cur_words + [word])
        if cur_words and estimate_text_width_px(cand, font_px, bold_factor) > (max_text_w if len(lines) + 1 >= est_lines else target_w):
            # Only wrap early at target_w if remaining words fit on remaining lines within max_text_w
            if estimate_text_width_px(cand, font_px, bold_factor) <= max_text_w:
                if len(words) - len(cur_words) >= 2:
                    lines.append(" ".join(cur_words))
                    cur_words = [word]
                    continue
            lines.append(" ".join(cur_words))
            cur_words = [word]
        else:
            cur_words.append(word)
    if cur_words:
        lines.append(" ".join(cur_words))

    # Double-check no line slightly exceeds max_text_w; greedy fallback if needed
    checked: List[str] = []
    for ln in lines:
        if estimate_text_width_px(ln, font_px, bold_factor) <= max_text_w or " " not in ln:
            checked.append(ln)
            continue
        sub_buf: List[str] = []
        for w in ln.split(" "):
            cand = " ".join(sub_buf + [w])
            if sub_buf and estimate_text_width_px(cand, font_px, bold_factor) > max_text_w:
                checked.append(" ".join(sub_buf))
                sub_buf = [w]
            else:
                sub_buf.append(w)
        if sub_buf:
            checked.append(" ".join(sub_buf))
    return checked


def wrap_block(text: str, font_px: float, max_text_w: float, bold_factor: float = 1.0) -> List[str]:
    raw_lines = [ln.strip() for ln in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    out: List[str] = []
    for rl in raw_lines:
        if estimate_text_width_px(rl, font_px, bold_factor) <= max_text_w:
            out.append(rl)
        else:
            out.extend(wrap_paragraph_balanced(rl, font_px, max_text_w, bold_factor=bold_factor))
    return out


def sanitize_ocr_bbox_for_cue(
    bbox: Optional[Dict[str, float]],
    cue_text: str = "",
    fallback_bbox: Optional[Dict[str, float]] = None,
) -> Optional[Dict[str, float]]:
    """Reject corrupt oversized OCR union boxes on sparse cues while preserving tall multi-line credits."""
    if not isinstance(bbox, dict) or not {"x", "y", "w", "h"}.issubset(bbox.keys()):
        return fallback_bbox
    try:
        w = float(bbox["w"])
        h = float(bbox["h"])
    except (TypeError, ValueError):
        return fallback_bbox
    if w < 0.02 or h < 0.01:
        return fallback_bbox
    line_cnt = max(1, len([ln for ln in (cue_text or "").splitlines() if ln.strip()]))
    max_plausible_h = (
        0.28 if line_cnt == 1 else (0.36 if line_cnt == 2 else (0.45 if line_cnt == 3 else min(0.92, line_cnt * 0.15)))
    )
    if h > max_plausible_h:
        return fallback_bbox
    return bbox


def _median_num(vals: List[float]) -> float:
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if len(s) % 2 == 1 else (s[m - 1] + s[m]) / 2.0


def _extract_seg_bbox_dict(seg: Any) -> Optional[Dict[str, float]]:
    import json as _json

    val = getattr(seg, "bbox", None)
    if isinstance(val, dict):
        return val
    raw_j = getattr(seg, "bbox_json", None)
    if isinstance(raw_j, str) and raw_j.strip():
        try:
            parsed = _json.loads(raw_j)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def infer_neighbor_ocr_fallbacks(segments: List[Any]) -> Dict[int, Dict[str, float]]:
    """
    Infer tight subtitle fallback bboxes from nearby clean cues on the same region
    when a cue is missing bbox or had an oversized corrupt OCR union box rejected.
    """
    if not segments:
        return {}

    clean_by_region: Dict[str, List[Dict[str, Any]]] = {}
    all_clean: List[Dict[str, Any]] = []

    for idx, seg in enumerate(segments):
        orig = (getattr(seg, "original_text", "") or "").strip()
        trans = (getattr(seg, "translated_text", "") or "").strip()
        clean = sanitize_ocr_bbox_for_cue(_extract_seg_bbox_dict(seg), orig or trans, None)
        if not clean:
            continue
        w = float(clean.get("w", 0.0))
        h = float(clean.get("h", 0.0))
        if h > 0.18 or (w * h) > 0.14:
            continue
        lines = [ln.strip() for ln in (orig or trans).splitlines() if ln.strip()]
        ref = {
            "idx": idx,
            "x": float(clean["x"]),
            "y": float(clean["y"]),
            "w": w,
            "h": h,
            "max_line_len": max((len(ln) for ln in lines), default=0),
            "line_cnt": max(1, len(lines)),
        }
        reg = str(getattr(seg, "region_id", None) or "bottom")
        all_clean.append(ref)
        clean_by_region.setdefault(reg, []).append(ref)

    if not all_clean:
        return {}

    fallbacks: Dict[int, Dict[str, float]] = {}
    for idx, seg in enumerate(segments):
        orig = (getattr(seg, "original_text", "") or "").strip()
        trans = (getattr(seg, "translated_text", "") or "").strip()
        if sanitize_ocr_bbox_for_cue(_extract_seg_bbox_dict(seg), orig or trans, None) is not None:
            continue

        reg = str(getattr(seg, "region_id", None) or "bottom")
        pool = clean_by_region.get(reg) or all_clean
        nearest = sorted(pool, key=lambda n: abs(int(n["idx"]) - idx))[:8]
        if not nearest:
            continue

        y_med = _median_num([float(n["y"]) for n in nearest])
        h_med = _median_num([float(n["h"]) for n in nearest])
        cx_med = _median_num([float(n["x"]) + float(n["w"]) / 2.0 for n in nearest])
        widths = [float(n["w"]) for n in nearest]
        char_ratios = [
            float(n["w"]) / int(n["max_line_len"])
            for n in nearest
            if int(n["max_line_len"]) >= 2
        ]

        cur_lines = [ln.strip() for ln in (orig or trans).splitlines() if ln.strip()]
        max_line_cur = max((len(ln) for ln in cur_lines), default=0)
        if char_ratios and max_line_cur >= 2:
            w_est = max(min(widths) * 0.9, _median_num(char_ratios) * max_line_cur)
        else:
            w_est = _median_num(widths)
        w_est = max(0.16, min(0.86, w_est))

        nb_line_med = _median_num([float(n["line_cnt"]) for n in nearest])
        h_est = h_med
        if len(cur_lines) > nb_line_med:
            max_fb_h = 0.85 if len(cur_lines) >= 4 else 0.32
            h_est = min(max_fb_h, h_med * (len(cur_lines) / max(1.0, nb_line_med)))

        x_est = max(0.02, min(0.98 - w_est, cx_med - w_est / 2.0))
        y_est = max(0.02, min(0.98 - h_est, y_med))
        fallbacks[idx] = {
            "x": round(x_est, 4),
            "y": round(y_est, 4),
            "w": round(w_est, 4),
            "h": round(h_est, 4),
        }

    return fallbacks


def compute_adaptive_mask_layout(
    *,
    primary_text: str,
    secondary_text: str = "",
    style_config: Dict[str, Any],
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    ocr_bbox: Optional[Dict[str, float]] = None,
    bottom_controls_px: int = 0,
) -> AdaptiveMaskLayout:
    """
    Compute adaptive subtitle box & layout:
    - Expands horizontally first up to safe video width (~92-94% default).
    - Fits text cleanly around ~2 balanced lines; shrinks font down to configurable minimum before extra wrap.
    - Covers OCR bounding box when present so original hardcoded text does not leak out.
    - Clamps inside video safe boundaries and pushes upward from bottom so bottom glyphs never clip.
    """
    scale_y = max(0.45, play_res_y / 480.0)
    base_font_px = max(12.0, float(style_config.get("font_size", 40)) * scale_y * 0.72)
    min_font_cfg = float(style_config.get("mask_min_font_size", 22) or 22)
    min_font_px = max(10.0, min(base_font_px, min_font_cfg * scale_y * 0.72))

    auto_layout = bool(style_config.get("mask_auto_layout", True))
    auto_size = bool(style_config.get("mask_auto_size", True))
    line_spacing = max(1.0, min(2.2, float(style_config.get("line_spacing", 1.25))))
    pad_x = max(4.0, float(style_config.get("bg_padding_x", 12)) * scale_y)
    pad_y = max(3.0, float(style_config.get("bg_padding_y", 6)) * scale_y)
    radius_px = max(0, int(round(float(style_config.get("bg_radius", 8)) * scale_y * 0.75)))

    alignment = int(style_config.get("alignment", 2) or 2)
    margin_v = max(8.0, float(style_config.get("margin_v", 28)) * scale_y)
    margin_l = max(8.0, float(style_config.get("margin_l", 20)) * scale_y)
    margin_r = max(8.0, float(style_config.get("margin_r", 20)) * scale_y)
    safe_margin_x = max(margin_l, margin_r, play_res_x * 0.025)
    safe_margin_top = max(margin_v, play_res_y * 0.025)
    safe_margin_bottom = max(margin_v, play_res_y * 0.025, float(bottom_controls_px))

    mask_enabled = bool(style_config.get("mask_enabled", False))
    max_width_pct = float(
        (style_config.get("mask_max_width_pct") if mask_enabled else None)
        or style_config.get("max_width_percent")
        or 94
    )
    max_width_pct = max(40.0, min(100.0, max_width_pct))
    max_height_pct = max(12.0, min(75.0, float(style_config.get("mask_max_height_pct", 38) or 38)))

    fixed_w_pct = style_config.get("mask_fixed_width_pct")
    fixed_h_px = style_config.get("mask_fixed_height_px")

    if not auto_size and fixed_w_pct is not None:
        max_box_w = min(play_res_x - safe_margin_x * 2, play_res_x * (max(20.0, min(100.0, float(fixed_w_pct))) / 100.0))
    else:
        max_box_w = min(play_res_x - safe_margin_x * 2, play_res_x * (max_width_pct / 100.0))
    max_box_w = max(120.0, max_box_w)

    if not mask_enabled:
        max_box_h = max(40.0, play_res_y - safe_margin_top - safe_margin_bottom)
    elif not auto_size and fixed_h_px is not None:
        max_box_h = min(play_res_y - safe_margin_top - safe_margin_bottom, max(24.0, float(fixed_h_px) * scale_y))
    else:
        max_box_h = min(play_res_y - safe_margin_top - safe_margin_bottom, play_res_y * (max_height_pct / 100.0))
    max_box_h = max(40.0, max_box_h)

    max_inner_w = max(60.0, max_box_w - pad_x * 2)
    max_inner_h = max(24.0, max_box_h - pad_y * 2)

    raw_p = [ln.strip() for ln in (primary_text or "").splitlines() if ln.strip()]
    raw_s = [ln.strip() for ln in (secondary_text or "").splitlines() if ln.strip()]
    nat_p = len(raw_p)
    nat_s = len(raw_s)
    nat_total = max(1, nat_p + nat_s)
    total_chars = sum(len(s) for s in raw_p) + sum(len(s) for s in raw_s)

    bold_factor = 1.07 if bool(style_config.get("bold", False)) else 1.0
    bg_enabled = bool(style_config.get("background_enabled", False)) or int(style_config.get("border_style", 1) or 1) == 3
    pad_for_text = pad_x * 2 if (mask_enabled or bg_enabled) else 8.0
    abs_max_box_w = max(120.0, min(play_res_x - 8.0, play_res_x * 0.96))
    abs_max_inner_w = max(60.0, abs_max_box_w - pad_for_text)

    balanced_wrap_w = min(max_inner_w, play_res_x * (max_width_pct / 100.0))
    init_wrap_w = min(max_inner_w, balanced_wrap_w * 1.06) if mask_enabled else balanced_wrap_w

    first_p = wrap_block(primary_text, base_font_px, init_wrap_w, bold_factor=bold_factor)
    first_s = wrap_block(secondary_text, max(8.0, base_font_px * 0.82), init_wrap_w, bold_factor=bold_factor) if secondary_text else []
    first_total_lines = len(first_p) + len(first_s)

    if nat_total <= 2:
        tier_height_frac = 0.26
    elif nat_total == 3:
        tier_height_frac = 0.32
    elif nat_total == 4:
        tier_height_frac = 0.35
    elif nat_total <= 6:
        tier_height_frac = 0.38
    else:
        tier_height_frac = 0.42

    effective_max_h = max_inner_h if mask_enabled else min(max_inner_h, play_res_y * tier_height_frac)
    first_h = len(first_p) * (base_font_px * line_spacing) + len(first_s) * (max(8.0, base_font_px * 0.82) * line_spacing)
    expanded_horizontally = False
    eff_wrap_w = init_wrap_w
    if not (mask_enabled and not auto_size) and (
        first_total_lines > nat_total or nat_total >= 3 or first_h > effective_max_h
    ):
        eff_wrap_w = max(init_wrap_w, abs_max_inner_w)
        expanded_horizontally = eff_wrap_w > init_wrap_w + 4.0

    long_thresh_p = eff_wrap_w / 0.76
    long_thresh_s = eff_wrap_w / (0.76 * 0.82)
    long_lines_count = (
        sum(1 for ln in raw_p if estimate_text_width_px(ln, base_font_px, bold_factor) > long_thresh_p)
        + sum(1 for ln in raw_s if estimate_text_width_px(ln, base_font_px * 0.82, bold_factor) > long_thresh_s)
    )

    if nat_total <= 1:
        tier_min_scale = 0.58 if total_chars > 130 else 0.76
    elif nat_total == 2:
        tier_min_scale = 0.56 if total_chars > 160 else 0.72
    elif nat_total == 3:
        tier_min_scale = 0.56 if total_chars > 220 else 0.68
    elif nat_total == 4:
        tier_min_scale = 0.52
    elif nat_total <= 6:
        tier_min_scale = 0.44
    else:
        tier_min_scale = 0.36

    min_auto_font_px = (
        min_font_px
        if mask_enabled
        else max(8.5 * scale_y, min(base_font_px, base_font_px * tier_min_scale))
    )
    if nat_total >= 3:
        base_line_cap = nat_total
    elif secondary_text and nat_p <= 1 and nat_s <= 1:
        base_line_cap = 3
    else:
        base_line_cap = max(nat_total, 2)
    target_line_cap = base_line_cap if mask_enabled else (base_line_cap + long_lines_count)

    allow_auto_shrink = auto_layout if mask_enabled else (not bool(style_config.get("manual_font_size", False)))
    cur_font = base_font_px
    p_lines: List[str] = []
    s_lines: List[str] = []
    while True:
        sec_font = max(8.0, cur_font * 0.82)
        p_lines = wrap_block(primary_text, cur_font, eff_wrap_w, bold_factor=bold_factor)
        s_lines = wrap_block(secondary_text, sec_font, eff_wrap_w, bold_factor=bold_factor) if secondary_text else []
        total_lines = len(p_lines) + len(s_lines)
        total_text_h = len(p_lines) * (cur_font * line_spacing) + len(s_lines) * (sec_font * line_spacing)
        if not allow_auto_shrink:
            break
        if (total_lines <= target_line_cap and total_text_h <= effective_max_h) or cur_font <= min_auto_font_px + 0.25:
            break
        cur_font = max(min_auto_font_px, cur_font - max(0.9, base_font_px * 0.06))

    sec_font = max(8.0, cur_font * 0.82)
    p_widths = [estimate_text_width_px(ln, cur_font, bold_factor) for ln in p_lines]
    s_widths = [estimate_text_width_px(ln, sec_font, bold_factor) for ln in s_lines]
    measured_text_w = max(p_widths + s_widths, default=0.0)
    measured_text_h = len(p_lines) * (cur_font * line_spacing) + len(s_lines) * (sec_font * line_spacing)
    clamped_max_box_w_eff = max(max_box_w, abs_max_box_w) if expanded_horizontally else max_box_w

    ocr_x1 = ocr_y1 = ocr_x2 = ocr_y2 = None
    ocr_w = ocr_h = 0.0
    clean_ocr_bbox = sanitize_ocr_bbox_for_cue(ocr_bbox, primary_text or secondary_text)
    if bool(style_config.get("mask_enabled", False)) and isinstance(clean_ocr_bbox, dict):
        ox = max(0.0, min(1.0, float(clean_ocr_bbox["x"])))
        oy = max(0.0, min(1.0, float(clean_ocr_bbox["y"])))
        ow = max(0.02, min(1.0, float(clean_ocr_bbox["w"])))
        oh = max(0.02, min(1.0, float(clean_ocr_bbox["h"])))
        ocr_x1 = ox * play_res_x
        ocr_y1 = oy * play_res_y
        ocr_x2 = min(float(play_res_x), (ox + ow) * play_res_x)
        ocr_y2 = min(float(play_res_y), (oy + oh) * play_res_y)
        ocr_w = max(0.0, ocr_x2 - ocr_x1)
        ocr_h = max(0.0, ocr_y2 - ocr_y1)

    text_slack = max(8.0, cur_font * 0.45) if measured_text_w > 0 else 0.0
    if not auto_size and fixed_w_pct is not None:
        box_w = clamped_max_box_w_eff
    else:
        box_w = min(clamped_max_box_w_eff, max(measured_text_w + pad_x * 2 + text_slack, ocr_w + pad_x))
    if not auto_size and fixed_h_px is not None:
        box_h = max(max_box_h, measured_text_h + pad_y * 2)
    else:
        box_h = max(measured_text_h + pad_y * 2, ocr_h + pad_y)
    box_w = min(float(play_res_x - 8), max(48.0, box_w))
    box_h = min(float(play_res_y - 8), max(28.0, box_h))

    # Determine desired center (cx, cy)
    raw_pos_x = style_config.get("pos_x")
    raw_pos_y = style_config.get("pos_y")
    h_mod = ((alignment - 1) % 3) + 1  # 1=left, 2=center, 3=right
    has_ocr_box = bool(style_config.get("mask_enabled", False)) and auto_layout and ocr_x1 is not None and ocr_y1 is not None
    use_manual_pos = (not has_ocr_box) and raw_pos_x is not None and raw_pos_y is not None
    if has_ocr_box and ocr_x1 is not None and ocr_x2 is not None and ocr_y1 is not None and ocr_y2 is not None:
        ocr_cx_norm = ((ocr_x1 + ocr_x2) / 2.0) / max(1.0, float(play_res_x))
        ocr_cy_norm = ((ocr_y1 + ocr_y2) / 2.0) / max(1.0, float(play_res_y))
        ocr_w_norm = ocr_w / max(1.0, float(play_res_x))
        is_off_center_mid_label = (
            0.32 < ocr_cy_norm < 0.68 and abs(ocr_cx_norm - 0.5) > 0.25 and ocr_w_norm < 0.35
        )
        if h_mod == 1:
            cx = (ocr_x1 + ocr_x2) / 2.0 if is_off_center_mid_label else (safe_margin_x + box_w / 2.0)
        elif h_mod == 3:
            cx = (ocr_x1 + ocr_x2) / 2.0 if is_off_center_mid_label else (play_res_x - safe_margin_x - box_w / 2.0)
        else:
            cx = (ocr_x1 + ocr_x2) / 2.0 if is_off_center_mid_label else (play_res_x / 2.0)
        cy = (ocr_y1 + ocr_y2) / 2.0
    elif use_manual_pos:
        cx = max(0.05, min(0.95, float(raw_pos_x))) * play_res_x
        anchor_y = max(0.04, min(0.98, float(raw_pos_y))) * play_res_y
        if alignment >= 7:
            cy = anchor_y + box_h / 2.0
        elif alignment >= 4:
            cy = anchor_y
        else:
            cy = anchor_y - box_h / 2.0
    else:
        if h_mod == 1:
            cx = safe_margin_x + box_w / 2.0
        elif h_mod == 3:
            cx = play_res_x - safe_margin_x - box_w / 2.0
        else:
            cx = play_res_x / 2.0

        if alignment >= 7:
            cy = safe_margin_top + box_h / 2.0
        elif alignment >= 4:
            cy = play_res_y / 2.0
        else:
            cy = play_res_y - safe_margin_bottom - box_h / 2.0

    # Clamp inside safe boundaries; when auto-masking bottom/top hardsubs, allow hugging close enough to cover ocr_y2 without stretching vertically
    pad_cover_y = max(5.0, pad_y * 0.7, play_res_y * 0.012)
    effective_bottom_margin = (
        max(4.0, min(safe_margin_bottom, play_res_y - (ocr_y2 + pad_cover_y)))
        if (has_ocr_box and ocr_y2 is not None)
        else safe_margin_bottom
    )
    min_bx = safe_margin_x if (not use_manual_pos) else 4.0
    max_bx = max(min_bx, (play_res_x - safe_margin_x if not use_manual_pos else play_res_x - 4.0) - box_w)
    min_by = (4.0 if has_ocr_box else safe_margin_top) if (not use_manual_pos) else 4.0
    max_by = max(min_by, (play_res_y - effective_bottom_margin if not use_manual_pos else play_res_y - 4.0) - box_h)

    box_x = max(min_bx, min(max_bx, cx - box_w / 2.0))
    box_y = max(min_by, min(max_by, cy - box_h / 2.0))

    # Ensure box covers OCR region horizontally & vertically when auto-masking on hardcoded subs (if fit permits)
    if has_ocr_box and ocr_x1 is not None and ocr_y1 is not None and ocr_x2 is not None and ocr_y2 is not None:
        pad_cover_x = max(10.0, pad_x * 0.9, play_res_x * 0.025)
        need_x1 = max(4.0, ocr_x1 - pad_cover_x)
        need_x2 = min(play_res_x - 4.0, ocr_x2 + pad_cover_x)
        if need_x1 < box_x:
            shift_or_w = min(max_box_w - box_w, box_x - need_x1)
            box_x = max(4.0, need_x1)
            box_w = min(play_res_x - box_x - 4.0, box_w + max(0.0, shift_or_w))
        if need_x2 > box_x + box_w:
            box_w = min(play_res_x - box_x - 4.0, max(box_w, need_x2 - box_x))

        need_y1 = max(4.0, ocr_y1 - pad_cover_y)
        need_y2 = min(play_res_y - 4.0, ocr_y2 + pad_cover_y)
        if need_y2 > box_y + box_h:
            box_h = min(play_res_y - box_y - 4.0, max(box_h, need_y2 - box_y))
        if need_y1 < box_y:
            extra_top = box_y - need_y1
            box_y = need_y1
            box_h = min(play_res_y - box_y - 4.0, box_h + extra_top)
        if box_y + box_h > play_res_y - 4.0:
            box_y = max(4.0, play_res_y - 4.0 - box_h)

    if h_mod == 1:
        text_x = int(round(box_x + pad_x))
        ass_align = 4
    elif h_mod == 3:
        text_x = int(round(box_x + box_w - pad_x))
        ass_align = 6
    else:
        text_x = int(round(box_x + box_w / 2.0))
        ass_align = 5
    text_y = int(round(box_y + box_h / 2.0))

    return AdaptiveMaskLayout(
        lines=p_lines + s_lines,
        primary_line_count=len(p_lines),
        secondary_line_count=len(s_lines),
        font_px=max(12, int(round(cur_font))),
        secondary_font_px=max(10, int(round(sec_font))),
        box_x=int(round(box_x)),
        box_y=int(round(box_y)),
        box_w=int(round(box_w)),
        box_h=int(round(box_h)),
        text_x=text_x,
        text_y=text_y,
        ass_alignment=ass_align,
        radius_px=radius_px,
        mask_color_ass=str(style_config.get("back_color") or "&H33000000"),
        max_box_w=int(round(min(float(play_res_x - 8), max(clamped_max_box_w_eff, eff_wrap_w + pad_for_text + max(12.0, cur_font * 0.7))))),
        expanded_horizontally=expanded_horizontally,
    )


def build_ass_vector_rect(width: int, height: int, radius: int = 0) -> str:
    """Build ASS vector drawing commands (local coordinates 0..width, 0..height) for a clean rounded/sharp box."""
    w = max(2, int(width))
    h = max(2, int(height))
    r = max(0, min(int(radius), w // 3, h // 3))
    if r <= 1:
        return f"m 0 0 l {w} 0 {w} {h} 0 {h}"
    # Approximate quarter-circle Bezier control offset (~0.5523 * r)
    k = max(1, int(round(r * 0.4477)))
    return (
        f"m {r} 0 "
        f"l {w - r} 0 "
        f"b {w - k} 0 {w} {k} {w} {r} "
        f"l {w} {h - r} "
        f"b {w} {h - k} {w - k} {h} {w - r} {h} "
        f"l {r} {h} "
        f"b {k} {h} 0 {h - k} 0 {h - r} "
        f"l 0 {r} "
        f"b 0 {k} {k} 0 {r} 0"
    )
