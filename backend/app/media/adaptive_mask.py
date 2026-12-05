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


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_text_width_px(text: str, font_px: float) -> float:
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
    return total


def wrap_paragraph_balanced(paragraph: str, font_px: float, max_text_w: float) -> List[str]:
    clean = " ".join((paragraph or "").split())
    if not clean:
        return []
    if estimate_text_width_px(clean, font_px) <= max_text_w:
        return [clean]

    words = clean.split(" ")
    if len(words) <= 1:
        # CJK or long unspaced string: split by characters proportionally
        out: List[str] = []
        buf = ""
        for ch in clean:
            cand = buf + ch
            if buf and estimate_text_width_px(cand, font_px) > max_text_w:
                out.append(buf)
                buf = ch
            else:
                buf = cand
        if buf:
            out.append(buf)
        return out

    # Compute balanced ~50/50 split when wrapping into 2 lines so both lines look centered and proportional
    total_w = estimate_text_width_px(clean, font_px)
    if total_w <= max_text_w * 1.85:
        best: Optional[List[str]] = None
        best_score = float("inf")
        for i in range(1, len(words)):
            l1 = " ".join(words[:i])
            l2 = " ".join(words[i:])
            w1 = estimate_text_width_px(l1, font_px)
            w2 = estimate_text_width_px(l2, font_px)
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
        if cur_words and estimate_text_width_px(cand, font_px) > (max_text_w if len(lines) + 1 >= est_lines else target_w):
            # Only wrap early at target_w if remaining words fit on remaining lines within max_text_w
            if estimate_text_width_px(cand, font_px) <= max_text_w:
                remaining_after = " ".join(words[words.index(word) :]) if word in words else word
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
        if estimate_text_width_px(ln, font_px) <= max_text_w or " " not in ln:
            checked.append(ln)
            continue
        sub_buf: List[str] = []
        for w in ln.split(" "):
            cand = " ".join(sub_buf + [w])
            if sub_buf and estimate_text_width_px(cand, font_px) > max_text_w:
                checked.append(" ".join(sub_buf))
                sub_buf = [w]
            else:
                sub_buf.append(w)
        if sub_buf:
            checked.append(" ".join(sub_buf))
    return checked


def wrap_block(text: str, font_px: float, max_text_w: float) -> List[str]:
    raw_lines = [ln.strip() for ln in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
    out: List[str] = []
    for rl in raw_lines:
        if estimate_text_width_px(rl, font_px) <= max_text_w:
            out.append(rl)
        else:
            out.extend(wrap_paragraph_balanced(rl, font_px, max_text_w))
    return out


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
    base_font_px = max(12.0, float(style_config.get("font_size", 44)) * scale_y * 0.72)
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

    nat_p = len([ln for ln in (primary_text or "").splitlines() if ln.strip()])
    nat_s = len([ln for ln in (secondary_text or "").splitlines() if ln.strip()])
    nat_total = max(1, nat_p + nat_s)

    balanced_wrap_w = min(max_inner_w, play_res_x * (max_width_pct / 100.0))
    eff_wrap_w = min(max_inner_w, balanced_wrap_w * 1.06) if mask_enabled else balanced_wrap_w

    cur_font = base_font_px
    p_lines: List[str] = []
    s_lines: List[str] = []
    while True:
        sec_font = max(8.0, cur_font * 0.82)
        p_lines = wrap_block(primary_text, cur_font, eff_wrap_w)
        s_lines = wrap_block(secondary_text, sec_font, eff_wrap_w) if secondary_text else []
        total_lines = len(p_lines) + len(s_lines)
        total_text_h = len(p_lines) * (cur_font * line_spacing) + len(s_lines) * (sec_font * line_spacing)
        target_line_cap = max(nat_total, 4 if (primary_text and secondary_text) else 2)
        if (not mask_enabled) or (not auto_layout):
            break
        if (total_lines <= target_line_cap and total_text_h <= max_inner_h) or cur_font <= min_font_px + 0.25:
            break
        cur_font = max(min_font_px, cur_font - max(1.0, base_font_px * 0.06))

    sec_font = max(8.0, cur_font * 0.82)
    p_widths = [estimate_text_width_px(ln, cur_font) for ln in p_lines]
    s_widths = [estimate_text_width_px(ln, sec_font) for ln in s_lines]
    measured_text_w = max(p_widths + s_widths, default=0.0)
    measured_text_h = len(p_lines) * (cur_font * line_spacing) + len(s_lines) * (sec_font * line_spacing)

    ocr_x1 = ocr_y1 = ocr_x2 = ocr_y2 = None
    ocr_w = ocr_h = 0.0
    if bool(style_config.get("mask_enabled", False)) and isinstance(ocr_bbox, dict) and {"x", "y", "w", "h"}.issubset(ocr_bbox.keys()):
        ox = max(0.0, min(1.0, float(ocr_bbox["x"])))
        oy = max(0.0, min(1.0, float(ocr_bbox["y"])))
        ow = max(0.02, min(1.0, float(ocr_bbox["w"])))
        oh = max(0.02, min(1.0, float(ocr_bbox["h"])))
        ocr_x1 = ox * play_res_x
        ocr_y1 = oy * play_res_y
        ocr_x2 = min(float(play_res_x), (ox + ow) * play_res_x)
        ocr_y2 = min(float(play_res_y), (oy + oh) * play_res_y)
        ocr_w = max(0.0, ocr_x2 - ocr_x1)
        ocr_h = max(0.0, ocr_y2 - ocr_y1)

    text_slack = max(8.0, cur_font * 0.45) if measured_text_w > 0 else 0.0
    if not auto_size and fixed_w_pct is not None:
        box_w = max_box_w
    else:
        box_w = min(max_box_w, max(measured_text_w + pad_x * 2 + text_slack, ocr_w + pad_x))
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
