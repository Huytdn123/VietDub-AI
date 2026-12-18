from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class SubtitleLimits:
    max_lines: int = 2
    max_chars_per_line: int = 54
    target_cps_min: float = 17.0
    target_cps_max: float = 20.0
    min_duration_seconds: float = 1.0
    max_duration_seconds: float = 7.0

    @classmethod
    def from_app_config(cls, cfg: Optional[Dict[str, object]]) -> "SubtitleLimits":
        if not cfg:
            return cls()
        return cls(
            max_lines=int(cfg.get("subtitle_max_lines") or 2),
            max_chars_per_line=int(cfg.get("subtitle_max_chars_per_line") or 54),
            target_cps_min=float(cfg.get("subtitle_target_cps_min") or 17.0),
            target_cps_max=float(cfg.get("subtitle_target_cps_max") or 20.0),
            min_duration_seconds=float(cfg.get("subtitle_min_duration") or 1.0),
            max_duration_seconds=float(cfg.get("subtitle_max_duration") or 7.0),
        )


@dataclass
class SegmentMetrics:
    line_count: int
    max_line_chars: int
    total_chars: int
    duration_seconds: float
    cps: float
    too_long: bool
    reasons: List[str] = field(default_factory=list)


@dataclass
class SmartFixProposal:
    action_kind: str  # wrap_lines | split_segment | ai_shorten
    issue_type: str
    severity: str
    reason: str
    suggested_translation: Optional[str] = None
    proposed_splits: List[Dict[str, object]] = field(default_factory=list)


_CONJUNCTIONS = {
    "và", "nhưng", "vì", "bởi", "nên", "rằng", "khi", "nếu", "mà", "hoặc",
    "tuy", "nhiên", "để", "nhằm", "trong", "khi", "sau", "trước",
    "and", "but", "because", "so", "which", "while", "although", "when", "if", "then", "or",
}
_WEAK_TRAILING_WORDS = {
    "của", "với", "cho", "từ", "trong", "trên", "dưới", "tại", "về", "ở",
    "bằng", "theo", "những", "các", "một", "là", "đã", "đang", "sẽ", "bị", "được",
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "with", "from", "by",
}
_HONORIFICS = {"ông", "bà", "cô", "chú", "anh", "chị", "em", "bác", "tiến", "giáo", "dr.", "mr.", "mrs.", "ms.", "prof."}


def _clean_single_line(text: str) -> str:
    return " ".join((text or "").replace("\r\n", "\n").split())


def measure_text_metrics(
    text: str,
    start_seconds: float,
    end_seconds: float,
    limits: SubtitleLimits,
) -> SegmentMetrics:
    raw = (text or "").replace("\r\n", "\n").strip()
    lines = [ln.strip() for ln in raw.split("\n") if ln.strip()] if raw else []
    line_count = len(lines)
    max_line = max((len(ln) for ln in lines), default=0)
    total_chars = len("".join(lines))
    dur = max(0.001, float(end_seconds) - float(start_seconds))
    cps = round(total_chars / dur, 2) if raw else 0.0

    reasons: List[str] = []
    if line_count > limits.max_lines:
        reasons.append(f"Số dòng vượt mức ({line_count}/{limits.max_lines} dòng)")
    if max_line > limits.max_chars_per_line:
        reasons.append(f"Dòng quá dài ({max_line}/{limits.max_chars_per_line} ký tự)")
    if raw and dur > limits.max_duration_seconds:
        reasons.append(f"Thời lượng vượt giới hạn ({dur:.1f}s > {limits.max_duration_seconds:.1f}s)")
    if raw and dur < limits.min_duration_seconds:
        reasons.append(f"Thời lượng quá ngắn ({dur:.2f}s < {limits.min_duration_seconds:.1f}s)")
    if raw and cps > limits.target_cps_max:
        reasons.append(f"Tốc độ đọc cao ({cps:.1f} > {limits.target_cps_max:.0f} ký tự/giây)")

    too_long = (
        line_count > limits.max_lines
        or max_line > limits.max_chars_per_line
        or (bool(raw) and cps > limits.target_cps_max)
        or (bool(raw) and dur > limits.max_duration_seconds)
    )
    return SegmentMetrics(
        line_count=line_count,
        max_line_chars=max_line,
        total_chars=total_chars,
        duration_seconds=round(dur, 3),
        cps=cps,
        too_long=too_long,
        reasons=reasons,
    )


def _is_capitalized_name_token(tok: str) -> bool:
    stripped = re.sub(r'^["\'(\[]+|["\',.!?:;)\]]+$', "", tok)
    if len(stripped) < 2:
        return False
    return stripped[0].isupper()


def _protected_split_gaps(words: List[str]) -> set[int]:
    """Return gap indices i (between words[i] and words[i+1]) that should NOT be split (e.g. proper names)."""
    protected: set[int] = set()
    for i in range(len(words) - 1):
        w0 = words[i]
        w1 = words[i + 1]
        clean0 = re.sub(r'[^\w.]', "", w0).lower()
        # Honorific + name
        if clean0 in _HONORIFICS and _is_capitalized_name_token(w1):
            protected.add(i)
            continue
        # Consecutive capitalized words (proper names like Nguyễn Văn A, VietDub AI, New York)
        # Do not protect across sentence-ending punctuation
        if not w0.endswith((".", "!", "?", ",", ";", ":")) and _is_capitalized_name_token(w0) and _is_capitalized_name_token(w1):
            # Allow protecting multi-word names; avoid locking sentence start unless w1 is also capitalized
            if i > 0 or (i + 2 < len(words) and _is_capitalized_name_token(words[i + 2])) or w1.isupper():
                protected.add(i)
    return protected


def _choose_best_split_index(words: List[str], target_char_ratio: float = 0.5) -> int:
    if len(words) <= 1:
        return 0
    protected = _protected_split_gaps(words)
    total_chars = sum(len(w) for w in words) + max(0, len(words) - 1)
    target_pos = total_chars * target_char_ratio

    best_idx = len(words) // 2 - 1
    best_score = -1e9
    prefix_len = 0

    for i in range(len(words) - 1):
        prefix_len += len(words[i]) + (1 if i > 0 else 0)
        w0 = words[i]
        w1_clean = re.sub(r"[^\w]", "", words[i + 1]).lower()
        w0_clean = re.sub(r"[^\w]", "", w0).lower()

        balance_penalty = abs(prefix_len - target_pos) / max(1.0, total_chars) * 40.0
        score = 50.0 - balance_penalty

        if w0.endswith((".", "!", "?", "。", "！", "？")):
            score += 45.0
        elif w0.endswith((";", ":", "—")):
            score += 30.0
        elif w0.endswith(","):
            score += 22.0

        if w1_clean in _CONJUNCTIONS:
            score += 14.0
        if w0_clean in _WEAK_TRAILING_WORDS:
            score -= 18.0
        if i in protected:
            score -= 80.0

        # Avoid ultra-tiny 1-word fragments unless forced
        if i == 0 or i == len(words) - 2:
            score -= 15.0

        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx


def auto_wrap_text(
    text: str,
    max_lines: int = 2,
    max_chars_per_line: int = 54,
) -> Tuple[str, bool]:
    """
    Wrap text into <= max_lines balanced lines <= max_chars_per_line without altering content.
    Returns (wrapped_text, fits_constraints).
    """
    single = _clean_single_line(text)
    if not single:
        return "", True
    if len(single) <= max_chars_per_line:
        return single, True

    words = single.split()
    if max_lines == 2 and len(words) >= 2:
        idx = _choose_best_split_index(words, target_char_ratio=0.5)
        l1 = " ".join(words[: idx + 1]).strip()
        l2 = " ".join(words[idx + 1 :]).strip()
        if l1 and l2 and len(l1) <= max_chars_per_line and len(l2) <= max_chars_per_line:
            return f"{l1}\n{l2}", True
        # Find any valid 2-line split that respects max_chars_per_line on both lines
        valid_splits: List[Tuple[int, str, str]] = []
        for k in range(len(words) - 1):
            a = " ".join(words[: k + 1]).strip()
            b = " ".join(words[k + 1 :]).strip()
            if len(a) <= max_chars_per_line and len(b) <= max_chars_per_line:
                valid_splits.append((abs(len(a) - len(b)), a, b))
        if valid_splits:
            valid_splits.sort(key=lambda item: item[0])
            _, best_a, best_b = valid_splits[0]
            return f"{best_a}\n{best_b}", True

    # General greedy balanced wrapping for max_lines
    lines: List[str] = []
    cur: List[str] = []
    for word in words:
        cand = (" ".join(cur) + " " + word).strip() if cur else word
        if len(cand) <= max_chars_per_line:
            cur.append(word)
        else:
            if cur:
                lines.append(" ".join(cur))
                cur = [word]
            else:
                lines.append(word)
                cur = []
    if cur:
        lines.append(" ".join(cur))

    fits = len(lines) <= max_lines and all(len(ln) <= max_chars_per_line for ln in lines)
    return "\n".join(lines), fits


def _split_words_into_k_parts(words: List[str], k: int) -> List[str]:
    if k <= 1 or len(words) <= 1:
        return [" ".join(words)]
    if k == 2:
        idx = _choose_best_split_index(words, target_char_ratio=0.5)
        left = " ".join(words[: idx + 1]).strip()
        right = " ".join(words[idx + 1 :]).strip()
        return [p for p in (left, right) if p]

    # Split first part ~ 1/k, then recurse on remaining k-1
    idx = _choose_best_split_index(words, target_char_ratio=1.0 / k)
    first = " ".join(words[: idx + 1]).strip()
    rest = _split_words_into_k_parts(words[idx + 1 :], k - 1)
    return ([first] if first else []) + rest


def semantic_split_segment(
    *,
    original_text: str,
    translated_text: str,
    start_seconds: float,
    end_seconds: float,
    limits: SubtitleLimits,
) -> Optional[List[Dict[str, object]]]:
    """
    Split an overly long subtitle into 2+ sequential non-overlapping parts strictly inside [start_seconds, end_seconds].
    Preserves 100% of original and translated content and re-checks CPS after split.
    """
    single_trans = _clean_single_line(translated_text)
    if not single_trans:
        return None
    words = single_trans.split()
    if len(words) < 3:
        return None

    total_dur = max(0.2, float(end_seconds) - float(start_seconds))
    max_block_chars = max(20, limits.max_lines * limits.max_chars_per_line)
    parts_needed_len = max(2, math.ceil(len(single_trans) / max_block_chars))
    parts_needed_dur = max(1, math.ceil(total_dur / max(1.0, limits.max_duration_seconds)))
    max_parts_by_min_dur = max(1, int(total_dur // max(0.5, limits.min_duration_seconds)))

    k_min = max(parts_needed_len, parts_needed_dur)
    k_max = min(len(words), max(2, max_parts_by_min_dur))
    if k_min < 2 or k_max < 2:
        return None
    k_min = min(k_min, k_max)

    chosen_parts: List[str] = []
    chosen_wrapped: List[str] = []
    for k_try in range(k_min, k_max + 1):
        cand_parts = _split_words_into_k_parts(words, k_try)
        if len(cand_parts) < 2:
            continue
        cand_wrapped_pairs = [auto_wrap_text(p, limits.max_lines, limits.max_chars_per_line) for p in cand_parts]
        chosen_parts = cand_parts
        chosen_wrapped = [w for w, _ in cand_wrapped_pairs]
        if all(fits for _, fits in cand_wrapped_pairs):
            break

    trans_parts = chosen_parts
    wrapped_trans_parts = chosen_wrapped
    if len(trans_parts) < 2:
        return None

    # Split original_text proportionally at word boundaries
    single_orig = _clean_single_line(original_text)
    orig_words = single_orig.split() if single_orig else []
    if len(orig_words) >= len(trans_parts):
        orig_parts = _split_words_into_k_parts(orig_words, len(trans_parts))
        while len(orig_parts) < len(trans_parts):
            orig_parts.append("")
    else:
        orig_parts = [single_orig] + [""] * (len(trans_parts) - 1)

    # Allocate timestamps strictly inside [start_seconds, end_seconds] without overlapping
    weights = [max(1, len(_clean_single_line(p))) for p in wrapped_trans_parts]
    total_w = sum(weights)
    cursor = float(start_seconds)
    result: List[Dict[str, object]] = []

    for idx, (orig_p, trans_p, w) in enumerate(zip(orig_parts, wrapped_trans_parts, weights)):
        if idx == len(weights) - 1:
            part_end = round(float(end_seconds), 3)
        else:
            alloc = total_dur * (w / total_w)
            part_end = round(min(float(end_seconds) - 0.1 * (len(weights) - 1 - idx), cursor + alloc), 3)
        part_start = round(cursor, 3)
        if part_end <= part_start:
            part_end = round(min(float(end_seconds), part_start + 0.2), 3)
        metrics = measure_text_metrics(trans_p, part_start, part_end, limits)
        result.append(
            {
                "start_seconds": part_start,
                "end_seconds": part_end,
                "original_text": orig_p,
                "translated_text": trans_p,
                "cps": metrics.cps,
                "line_count": metrics.line_count,
                "max_line_chars": metrics.max_line_chars,
            }
        )
        cursor = part_end

    return result


def build_smart_length_proposal(
    *,
    original_text: str,
    translated_text: str,
    start_seconds: float,
    end_seconds: float,
    limits: SubtitleLimits,
    ai_shorten_fn: Optional[Callable[[str, str, int, int, int], Tuple[str, str]]] = None,
) -> Optional[SmartFixProposal]:
    """
    Order of proposals when subtitle is too long:
    1. Auto line wrapping without changing content.
    2. Semantic split into 2+ sequential subtitles within original time bounds.
    3. Optional AI shortening preserving meaning if CPS still exceeds target.
    """
    trans = (translated_text or "").strip()
    if not trans:
        return None

    m = measure_text_metrics(trans, start_seconds, end_seconds, limits)
    if not m.too_long:
        return None

    # Step 1: Auto line wrap without altering text or timing
    wrapped, wrap_fits = auto_wrap_text(trans, limits.max_lines, limits.max_chars_per_line)
    if wrap_fits and m.cps <= limits.target_cps_max and m.duration_seconds <= limits.max_duration_seconds:
        if wrapped != trans.replace("\r\n", "\n"):
            return SmartFixProposal(
                action_kind="wrap_lines",
                issue_type="subtitle_too_long",
                severity="warning",
                reason=(
                    f"Tự động xuống dòng cân đối ({limits.max_lines} dòng, ≤ {limits.max_chars_per_line} ký tự/dòng) "
                    "mà không làm thay đổi nội dung hay timestamp."
                ),
                suggested_translation=wrapped,
            )
        return None

    # Step 2: Semantic split if text exceeds max block capacity or duration > max_duration
    max_block_chars = limits.max_lines * limits.max_chars_per_line
    fallback_splits: Optional[List[Dict[str, object]]] = None
    if m.total_chars > max_block_chars or m.duration_seconds > limits.max_duration_seconds or not wrap_fits:
        splits = semantic_split_segment(
            original_text=original_text,
            translated_text=trans,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            limits=limits,
        )
        if splits and len(splits) >= 2:
            fallback_splits = splits
            max_split_cps = max(float(p["cps"]) for p in splits)
            all_splits_fit_lines = all(
                int(p["line_count"]) <= limits.max_lines and int(p["max_line_chars"]) <= limits.max_chars_per_line
                for p in splits
            )
            if all_splits_fit_lines and (max_split_cps <= limits.target_cps_max or ai_shorten_fn is None):
                return SmartFixProposal(
                    action_kind="split_segment",
                    issue_type="subtitle_too_long",
                    severity="warning",
                    reason=(
                        f"Phụ đề quá dài ({m.total_chars} ký tự, {m.cps:.1f} CPS). "
                        f"Đề xuất tách thành {len(splits)} câu theo ranh giới ngữ nghĩa "
                        f"(CPS sau tách ≤ {max_split_cps:.1f}, giữ nguyên khoảng thời gian gốc)."
                    ),
                    proposed_splits=splits,
                )

    # Step 3: AI concise rephrasing preserving meaning if CPS still too high (or line/dur didn't allow clean split)
    if ai_shorten_fn is not None and m.cps > limits.target_cps_max:
        target_total = min(
            limits.max_lines * limits.max_chars_per_line,
            max(18, int(math.floor(m.duration_seconds * limits.target_cps_max))),
        )
        try:
            shortened, ai_reason = ai_shorten_fn(
                original_text,
                trans,
                target_total,
                limits.max_chars_per_line,
                limits.max_lines,
            )
            if shortened:
                wrapped_short, _ = auto_wrap_text(shortened, limits.max_lines, limits.max_chars_per_line)
                new_m = measure_text_metrics(wrapped_short, start_seconds, end_seconds, limits)
                if new_m.total_chars < m.total_chars:
                    return SmartFixProposal(
                        action_kind="ai_shorten",
                        issue_type="subtitle_too_long",
                        severity="warning",
                        reason=(
                            f"Tốc độ đọc cao ({m.cps:.1f} CPS > {limits.target_cps_max:.0f}). "
                            f"AI rút gọn còn {new_m.cps:.1f} CPS mà vẫn giữ nguyên ý nghĩa"
                            + (f": {ai_reason}" if ai_reason else ".")
                        ),
                        suggested_translation=wrapped_short,
                    )
        except Exception:
            pass

    if fallback_splits and len(fallback_splits) >= 2:
        max_split_cps = max(float(p["cps"]) for p in fallback_splits)
        return SmartFixProposal(
            action_kind="split_segment",
            issue_type="subtitle_too_long",
            severity="warning",
            reason=(
                f"Phụ đề quá dài ({m.total_chars} ký tự). "
                f"Đề xuất tách thành {len(fallback_splits)} câu liên tiếp theo ngữ nghĩa (CPS ≤ {max_split_cps:.1f})."
            ),
            proposed_splits=fallback_splits,
        )

    # Fallback to line wrap if text wasn't wrapped yet, or semantic split if possible
    if wrapped != trans.replace("\r\n", "\n"):
        return SmartFixProposal(
            action_kind="wrap_lines",
            issue_type="subtitle_too_long",
            severity="warning",
            reason=f"Đề xuất xuống dòng gọn hơn ({'; '.join(m.reasons)}).",
            suggested_translation=wrapped,
        )
    return None


def extend_segment_timings_for_cps(
    segments: List[Any],
    limits: SubtitleLimits,
    *,
    min_gap_seconds: float = 0.08,
    max_extend_seconds: float = 2.0,
    media_duration_seconds: Optional[float] = None,
) -> int:
    """
    Safely extend `end_seconds` into available trailing gap for high-CPS segments
    without changing `start_seconds`, text, or overlapping the next segment in the same region.
    """
    if not segments:
        return 0

    by_region: Dict[str, List[Any]] = {}
    for seg in segments:
        reg = str(getattr(seg, "region_id", None) or "default")
        by_region.setdefault(reg, []).append(seg)

    updated = 0
    for group in by_region.values():
        group.sort(key=lambda s: (float(getattr(s, "start_seconds", 0.0)), int(getattr(s, "segment_index", 0) or 0)))
        for idx, seg in enumerate(group):
            start = float(getattr(seg, "start_seconds", 0.0))
            end = float(getattr(seg, "end_seconds", start))
            text = (getattr(seg, "translated_text", None) or getattr(seg, "original_text", None) or "").strip()
            if not text:
                continue

            m = measure_text_metrics(text, start, end, limits)
            if m.cps <= limits.target_cps_max:
                continue

            needed_dur = m.total_chars / max(1.0, float(limits.target_cps_max))
            target_end = min(
                end + max_extend_seconds,
                start + float(limits.max_duration_seconds),
                start + needed_dur,
            )

            if idx + 1 < len(group):
                max_allowed_end = float(getattr(group[idx + 1], "start_seconds", end)) - min_gap_seconds
            elif media_duration_seconds and media_duration_seconds > 0:
                max_allowed_end = float(media_duration_seconds)
            else:
                max_allowed_end = end + max_extend_seconds

            if media_duration_seconds and media_duration_seconds > 0:
                max_allowed_end = min(max_allowed_end, float(media_duration_seconds))

            new_end = round(min(target_end, max_allowed_end), 3)
            if new_end > end + 0.04:
                seg.end_seconds = new_end
                updated += 1

    return updated
