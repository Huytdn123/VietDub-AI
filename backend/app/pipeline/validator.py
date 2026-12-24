from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from app.pipeline.smart_fix import SubtitleLimits, measure_text_metrics
from app.pipeline.text_filters import is_credit_or_metadata_line

_SENTENCE_SPLIT_RE = re.compile(r"[.!?。！？]+")


def _sentence_count(text: str) -> int:
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text or "") if p.strip()]
    return max(1, len(parts)) if (text or "").strip() else 0


def validate_segments(
    segments: List[Any],
    limits: Optional[SubtitleLimits] = None,
) -> Dict[str, List[str]]:
    """
    Validate subtitle segments for quality, readability (lines, chars/line, CPS, duration),
    and timing issues without mutating timestamps.
    """
    cfg = limits or SubtitleLimits()
    issues_by_id: Dict[str, List[str]] = {}
    ordered = sorted(segments, key=lambda s: (float(s.start_seconds), int(s.segment_index)))

    prev = None
    for seg in ordered:
        seg_id = str(seg.id)
        issues: List[str] = []
        orig = (seg.original_text or "").strip()
        trans = (seg.translated_text or "").strip()
        start = float(seg.start_seconds)
        end = float(seg.end_seconds)
        dur = end - start

        # Timestamp checks
        if start < 0 or end <= start:
            issues.append("Timestamp không hợp lệ (end <= start hoặc < 0)")
        else:
            if dur > cfg.max_duration_seconds:
                issues.append(f"Thời lượng câu quá dài ({dur:.1f}s > {cfg.max_duration_seconds:.1f}s)")
            elif dur < cfg.min_duration_seconds:
                issues.append(f"Thời lượng câu quá ngắn ({dur:.2f}s < {cfg.min_duration_seconds:.1f}s)")

        if prev is not None and start < float(prev.end_seconds) - 0.02:
            issues.append("Timestamp chồng lấn với câu trước")

        # Skip content/readability warnings on auto-detected end-credits (unless timestamp is invalid)
        is_credit = getattr(seg, "review_status", None) == "skipped_credit" or is_credit_or_metadata_line(orig, trans)
        if is_credit:
            issues_by_id[seg_id] = issues
            prev = seg
            continue

        # Content & translation checks
        if orig and not trans:
            issues.append("Chưa có bản dịch tiếng Việt")
        elif orig and trans:
            orig_sentences = _sentence_count(orig)
            trans_sentences = _sentence_count(trans)
            if orig_sentences >= 3 and trans_sentences == 1 and len(trans) < len(orig) * 0.35:
                issues.append("Có dấu hiệu thiếu nội dung hoặc bị tóm tắt")
            if len(orig) > 35 and len(trans) < len(orig) * 0.25:
                issues.append("Bản dịch quá ngắn bất thường so với câu gốc")
            elif len(orig) > 10 and len(trans) > len(orig) * 3.2:
                issues.append("Bản dịch quá dài bất thường so với câu gốc")
            orig_lines = [ln for ln in orig.replace("\r\n", "\n").split("\n") if ln.strip()]
            trans_lines = [ln for ln in trans.replace("\r\n", "\n").split("\n") if ln.strip()]
            if len(orig_lines) >= 2 and len(trans_lines) != len(orig_lines):
                issues.append(
                    f"Số dòng bản dịch ({len(trans_lines)}) chưa khớp cấu trúc {len(orig_lines)} dòng gốc — cần kiểm tra."
                )

        # Subtitle readability (lines, chars per line, CPS)
        if trans:
            metrics = measure_text_metrics(trans, start, end, cfg)
            if metrics.line_count > cfg.max_lines:
                issues.append(f"Quá số dòng cho phép ({metrics.line_count}/{cfg.max_lines} dòng)")
            if metrics.max_line_chars > cfg.max_chars_per_line:
                issues.append(
                    f"Phụ đề quá dài trên một dòng ({metrics.max_line_chars}/{cfg.max_chars_per_line} ký tự)"
                )
            if dur > 0.25 and metrics.cps > cfg.target_cps_max:
                issues.append(
                    f"Tốc độ đọc quá nhanh ({metrics.cps:.1f} > {cfg.target_cps_max:.0f} ký tự/giây)"
                )

        # Duplicate detection
        if prev is not None:
            prev_orig = (prev.original_text or "").strip().lower()
            prev_trans = (prev.translated_text or "").strip().lower()
            if orig and orig.lower() == prev_orig and abs(start - float(prev.end_seconds)) < 0.5:
                issues.append("Câu gốc bị lặp lại liên tiếp")
            elif trans and trans.lower() == prev_trans and abs(start - float(prev.end_seconds)) < 0.5:
                issues.append("Bản dịch bị lặp lại liên tiếp")

        issues_by_id[seg_id] = issues
        prev = seg

    return issues_by_id
