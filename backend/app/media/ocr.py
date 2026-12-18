from __future__ import annotations

import ctypes
import difflib
import gc
import logging
import math
import os
import re
import threading
import time
import unicodedata
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.media.subtitle_io import SubtitleCue

_QBOX_SCALE = 200


def _quantize_qbox(ux1: float, uy1: float, ux2: float, uy2: float) -> Tuple[int, int, int, int]:
    """Quantize normalized [0, 1] box outward onto _QBOX_SCALE grid so edges never clip text."""
    return (
        max(0, min(_QBOX_SCALE, int(math.floor(ux1 * _QBOX_SCALE)))),
        max(0, min(_QBOX_SCALE, int(math.floor(uy1 * _QBOX_SCALE)))),
        max(1, min(_QBOX_SCALE, int(math.ceil(ux2 * _QBOX_SCALE)))),
        max(1, min(_QBOX_SCALE, int(math.ceil(uy2 * _QBOX_SCALE)))),
    )


class OcrProcessingError(RuntimeError):
    """Raised when OCR engine cannot process burned-in subtitles."""


class OcrImageProcessingError(OcrProcessingError):
    """Raised when reading/decoding/preprocessing an image frame fails inside OCR."""


class _RapidOcrEmptyLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            return "text detection result is empty" not in record.getMessage().lower()
        except Exception:
            return True


@dataclass
class BurnedInProbeResult:
    has_burned_in_subtitles: bool
    sample_texts: List[str] = field(default_factory=list)
    hit_frames: int = 0
    checked_frames: int = 0
    avg_confidence: float = 0.0
    confidence_level: str = "none"  # high | medium | low | none
    ocr_status: str = "not_run"  # not_run | detected
    detected_roi_boxes: List[Dict[str, float]] = field(default_factory=list)


@dataclass
class OcrFrameDebug:
    timestamp: float
    roi_box: List[int]
    raw_count: int
    raw_texts: List[str] = field(default_factory=list)
    normalized_text: str = ""
    confidence: float = 0.0
    kept_count: int = 0
    status: str = "empty"  # kept | rejected | empty | reused
    reject_reasons: List[str] = field(default_factory=list)


@dataclass
class OcrExtractionReport:
    ocr_status: str = "failed"  # extracted | low_confidence | failed
    ocr_mode: str = "balanced"  # fast | balanced | accurate
    roi_box_used: Dict[str, float] = field(default_factory=lambda: {"x": 0.0, "y": 0.72, "w": 1.0, "h": 0.28})
    frames_total_video: int = 0
    frames_sampled: int = 0
    frames_ocr_executed: int = 0
    frames_with_text: int = 0
    frames_empty: int = 0
    frames_reused_active_box: int = 0
    frames_skipped_unchanged: int = 0
    frames_skipped_low_edge: int = 0
    adaptive_slowdown_skips: int = 0
    image_error_count: int = 0
    image_error_samples: List[str] = field(default_factory=list)
    raw_detections: int = 0
    valid_detections: int = 0
    filtered_out: int = 0
    rejection_reasons: Dict[str, int] = field(default_factory=dict)
    raw_spans_before_merge: int = 0
    segments_after_grouping: int = 0
    avg_confidence: float = 0.0
    coverage_ratio: float = 0.0
    missing_intervals: List[Dict[str, float]] = field(default_factory=list)
    uncertain_gaps: bool = False
    sample_frames: List[Dict[str, Any]] = field(default_factory=list)
    failure_reason: Optional[str] = None
    first_failing_stage: Optional[str] = None
    roi_bottom_ratio: float = 0.28
    sample_fps: float = 2.0
    sample_interval_seconds: float = 0.5
    elapsed_seconds: float = 0.0
    ram_mb: float = 0.0
    cpu_percent: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


OCR_MODE_PRESETS: Dict[str, Dict[str, float]] = {
    "fast": {"fps": 1.0, "max_backoff_sec": 2.0, "empty_trigger": 4.0, "midpoint_min_gap": 0.45},
    "balanced": {"fps": 2.0, "max_backoff_sec": 1.0, "empty_trigger": 6.0, "midpoint_min_gap": 0.35},
    "accurate": {"fps": 4.0, "max_backoff_sec": 0.40, "empty_trigger": 12.0, "midpoint_min_gap": 0.22},
}


def get_safe_process_ram_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        c = _PMC()
        c.cb = ctypes.sizeof(_PMC)
        hp_fn = ctypes.windll.kernel32.GetCurrentProcess
        hp_fn.restype = wintypes.HANDLE
        hp = hp_fn()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
        if fn:
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            if fn(hp, ctypes.byref(c), c.cb):
                return round(c.WorkingSetSize / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return 0.0


_OCR_LOCK = threading.Lock()
_RAPIDOCR_SINGLETON = None
_CPU_COUNT = os.cpu_count() or 4
# Use most CPU cores when the machine is idle (leaving 2 logical cores for instant OS/input wakeups)
_OCR_THREADS = max(2, _CPU_COUNT - 2) if _CPU_COUNT >= 6 else max(2, _CPU_COUNT - 1)
_CV2_THREADS = max(2, min(4, _CPU_COUNT // 4))
_THREAD_PRIORITY_BELOW_NORMAL = -1
_THREAD_PRIORITY_LOWEST = -2
_USER_ACTIVE_WINDOW_SEC = 2.0
_CV2_THREADS_CONFIGURED = False


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def _user_idle_seconds() -> float:
    """Return seconds since last keyboard/mouse input on Windows; large value on non-Windows."""
    if os.name != "nt":
        return 999.0
    try:
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            tick = ctypes.windll.kernel32.GetTickCount()
            return ((tick - lii.dwTime) & 0xFFFFFFFF) / 1000.0
    except Exception:
        pass
    return 999.0


def _configure_opencv_threads() -> None:
    global _CV2_THREADS_CONFIGURED
    if _CV2_THREADS_CONFIGURED:
        return
    try:
        cv2.setNumThreads(_CV2_THREADS)
    except Exception:
        pass
    _CV2_THREADS_CONFIGURED = True


@contextmanager
def _adaptive_ocr_thread_priority():
    """
    Adaptive Windows scheduling for OCR threads:
    - Idle (>= 2s without input): BELOW_NORMAL (-1), zero sleep -> uses full available CPU fast.
    - Active (< 2s since keyboard/mouse/hotkey input): LOWEST (-2) + brief yield -> yields immediately to UI/Snipping Tool.
    """
    if os.name != "nt":
        yield False
        return
    user_active = _user_idle_seconds() < _USER_ACTIVE_WINDOW_SEC
    target_prio = _THREAD_PRIORITY_LOWEST if user_active else _THREAD_PRIORITY_BELOW_NORMAL
    k32 = None
    h_thread = None
    prev_prio = None
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.GetThreadPriority.argtypes = [ctypes.c_void_p]
        k32.GetThreadPriority.restype = ctypes.c_int
        k32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k32.SetThreadPriority.restype = ctypes.c_int
        h_thread = k32.GetCurrentThread()
        prev_prio = k32.GetThreadPriority(h_thread)
        k32.SetThreadPriority(h_thread, target_prio)
    except Exception:
        prev_prio = None
    try:
        yield user_active
    finally:
        if k32 is not None and h_thread is not None and prev_prio is not None and prev_prio != 0x7FFFFFFF:
            try:
                k32.SetThreadPriority(h_thread, prev_prio)
            except Exception:
                pass
_ALNUM_RE = re.compile(r"[\w\u00C0-\u1EF9\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_CJK_GAP_RE = re.compile(
    r"(?<=[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af])\s+(?=[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af])"
)


def _normalize_ocr_text(text: str) -> str:
    lines = []
    for raw_line in unicodedata.normalize("NFKC", text or "").splitlines():
        compact = " ".join(raw_line.strip().split())
        if not compact:
            continue
        compact = _CJK_GAP_RE.sub("", compact)
        lines.append(compact)
    return "\n".join(lines).strip()


def _text_similarity(a: str, b: str) -> float:
    na = " ".join(_normalize_ocr_text(a).splitlines()).lower()
    nb = " ".join(_normalize_ocr_text(b).splitlines()).lower()
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _install_rapidocr_log_filter() -> None:
    flt = _RapidOcrEmptyLogFilter()
    for name in ("RapidOCR", "rapidocr"):
        lgr = logging.getLogger(name)
        if not any(isinstance(f, _RapidOcrEmptyLogFilter) for f in lgr.filters):
            lgr.addFilter(flt)
        for h in lgr.handlers:
            if not any(isinstance(f, _RapidOcrEmptyLogFilter) for f in h.filters):
                h.addFilter(flt)


_ORT_SPIN_PATCHED = False


def _disable_ort_spinning_once() -> None:
    """Disable ONNX Runtime busy-spin loops so idle OCR threads stop burning CPU and causing OS micro-stutter."""
    global _ORT_SPIN_PATCHED
    if _ORT_SPIN_PATCHED:
        return
    try:
        from rapidocr.inference_engine.onnxruntime.main import OrtInferSession

        orig_init = OrtInferSession._init_sess_opts

        @staticmethod  # type: ignore[misc]
        def _patched_init_sess_opts(cfg):
            sess_opt = orig_init(cfg)
            try:
                sess_opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
                sess_opt.add_session_config_entry("session.inter_op.allow_spinning", "0")
            except Exception:
                pass
            return sess_opt

        OrtInferSession._init_sess_opts = _patched_init_sess_opts
        _ORT_SPIN_PATCHED = True
    except Exception:
        pass


def _get_rapidocr_engine():
    global _RAPIDOCR_SINGLETON
    _configure_opencv_threads()
    with _OCR_LOCK:
        if _RAPIDOCR_SINGLETON is None:
            try:
                _disable_ort_spinning_once()
                from rapidocr import RapidOCR

                _RAPIDOCR_SINGLETON = RapidOCR(
                    params={
                        "Global.use_cls": False,
                        "Det.limit_type": "max",
                        "Det.limit_side_len": 960,
                        "EngineConfig.onnxruntime.intra_op_num_threads": _OCR_THREADS,
                        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                    }
                )
                _install_rapidocr_log_filter()
            except Exception as exc:
                raise OcrProcessingError(f"Không thể khởi tạo RapidOCR: {exc}") from exc
        else:
            _install_rapidocr_log_filter()
        return _RAPIDOCR_SINGLETON


def _extract_ocr_items_with_boxes(engine, roi_bgr: np.ndarray) -> List[Tuple[Tuple[float, float, float, float], str, float]]:
    """
    Run RapidOCR safely and return [(norm_box (nx1, ny1, nx2, ny2), text, score), ...].
    Distinguishes normal empty detection ([]) from image/inference errors (OcrImageProcessingError).
    """
    if roi_bgr is None or not isinstance(roi_bgr, np.ndarray) or roi_bgr.ndim < 2:
        raise OcrImageProcessingError("Khung hình ROI không hợp lệ hoặc bị rỗng.")
    h, w = roi_bgr.shape[:2]
    if h <= 4 or w <= 4:
        raise OcrImageProcessingError(f"Kích thước vùng ROI quá nhỏ ({w}x{h}).")

    pad = 16
    padded_bgr = cv2.copyMakeBorder(roi_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    try:
        with _adaptive_ocr_thread_priority() as user_active:
            with _OCR_LOCK:
                result = engine(padded_bgr)
        # Only yield when the user is actively interacting (typing, clicking, Win+Shift+S); zero sleep when idle
        if user_active:
            time.sleep(0.015)
    except Exception as exc:
        raise OcrImageProcessingError(f"Lỗi xử lý ảnh trong RapidOCR: {exc}") from exc

    items: List[Tuple[Tuple[float, float, float, float], str, float]] = []
    boxes = getattr(result, "boxes", None)
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)

    if txts:
        for idx, raw_txt in enumerate(txts):
            txt = str(raw_txt or "").strip()
            if not txt:
                continue
            score = float(scores[idx]) if scores is not None and idx < len(scores) else 0.85
            if boxes is not None and idx < len(boxes):
                pts = boxes[idx]
                xs = [float(p[0]) - pad for p in pts]
                ys = [float(p[1]) - pad for p in pts]
                nx1 = max(0.0, min(1.0, min(xs) / w))
                ny1 = max(0.0, min(1.0, min(ys) / h))
                nx2 = max(nx1, min(1.0, max(xs) / w))
                ny2 = max(ny1, min(1.0, max(ys) / h))
            else:
                nx1, ny1, nx2, ny2 = 0.2, 0.2, 0.8, 0.8
            items.append(((nx1, ny1, nx2, ny2), txt, score))
        return items

    # Legacy tuple fallback
    if isinstance(result, tuple) and result and isinstance(result[0], list):
        for entry in result[0]:
            if len(entry) >= 2 and isinstance(entry[1], str) and entry[1].strip():
                pts = entry[0]
                score = float(entry[2]) if len(entry) >= 3 else 0.85
                xs = [float(p[0]) - pad for p in pts]
                ys = [float(p[1]) - pad for p in pts]
                nx1 = max(0.0, min(1.0, min(xs) / w))
                ny1 = max(0.0, min(1.0, min(ys) / h))
                nx2 = max(nx1, min(1.0, max(xs) / w))
                ny2 = max(ny1, min(1.0, max(ys) / h))
                items.append(
                    (
                        (nx1, ny1, nx2, ny2),
                        entry[1].strip(),
                        score,
                    )
                )
    return items


def _is_gibberish_latin_noise(norm: str, score: float) -> bool:
    """Reject background fence/straw/texture OCR hallucinations (e.g. MASMA, VEJNA, KESNNSSNSK, MiN)."""
    cjk_count = len(_CJK_RE.findall(norm))
    if cjk_count > 0 or not norm.isascii():
        return False
    tokens = norm.split()
    if len(tokens) != 1:
        return False
    tok = tokens[0]
    letters = [ch for ch in tok if ch.isalpha()]
    if len(letters) < 3:
        return False
    # Ignore pure tokens with common sentence punctuation at high confidence unless unreadable
    alpha_str = "".join(letters)
    vowels = sum(1 for ch in alpha_str.lower() if ch in "aeiouy")
    vowel_ratio = vowels / float(len(alpha_str))
    # Extreme consonant streaks, vowel starvation, or single-letter repeats (e.g. KESNNSSNSK, WXKKAAK, XXXX)
    if re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", alpha_str.lower()):
        return True
    if len(set(alpha_str.lower())) == 1 and len(alpha_str) >= 3:
        return True
    if len(alpha_str) <= 6 and re.search(r"(.)\1{2,}", alpha_str.lower()):
        return True
    if len(alpha_str) >= 5 and vowel_ratio < 0.18:
        return True
    # Weird mixed internal uppercase inside one short word (e.g. MiN, rAnD)
    if len(alpha_str) <= 6 and any(ch.islower() for ch in alpha_str) and any(ch.isupper() for ch in alpha_str[1:]):
        if score < 0.96:
            return True
    # Single unpunctuated ALL-CAPS isolated token needs high confidence (blocks MASMA/VEJNA/VMOEO on textures)
    if tok.isalpha() and tok.isupper() and len(tok) <= 12 and score < 0.88:
        return True
    # Mixed-case short single word with mediocre confidence on scene textures (e.g. Mio at 0.88)
    if tok.isalpha() and len(tok) <= 4 and score < 0.91:
        return True
    return False


def _box_reject_reason(
    box: Tuple[float, float, float, float],
    text: str,
    score: float,
    roi_h: int,
    full_frame_h: int,
) -> Optional[str]:
    norm = _normalize_ocr_text(text)
    if not norm:
        return "empty_after_norm"

    cjk_count = len(_CJK_RE.findall(norm))
    alnum_count = len(_ALNUM_RE.findall(norm))
    if cjk_count == 0 and alnum_count < 2:
        return "too_short"
    if cjk_count >= 1 and alnum_count < 1:
        return "too_short"

    # Reject pure short numeric hallucinations or isolated packaging unit stamps (e.g. "25", "2.80mm")
    if cjk_count == 0 and re.fullmatch(r"[\d\s.,:%\-/#]+", norm) and len(norm) <= 5:
        return "pure_digits_noise"
    if cjk_count == 0 and re.fullmatch(r"\d+(?:\.\d+)?\s*(?:mm|cm|ml|mg|kg|mah|hz|gb|mb|kb)", norm.lower()):
        return "latin_texture_noise"

    if _is_gibberish_latin_noise(norm, float(score)):
        return "latin_texture_noise"

    # Single-character CJK or ultra-short <=2 char non-CJK requires strict confidence to block texture artifacts (e.g. "LA", "II")
    if cjk_count == 1 and len(norm) <= 1:
        min_score = 0.72
    elif cjk_count == 0 and len(norm) <= 2:
        min_score = 0.88
    elif len(norm) <= 2:
        min_score = 0.62
    else:
        min_score = 0.42
    if score < min_score:
        return "low_confidence"

    nx1, ny1, nx2, ny2 = box
    bw = max(0.001, nx2 - nx1)
    bh = max(0.001, ny2 - ny1)
    cx = (nx1 + nx2) / 2.0

    # Reject narrow/vertical 1-2 char Latin fragments from sticks/branches/clothes
    if cjk_count == 0 and len(norm) <= 2 and (bw < 0.04 or bh > bw * 1.4):
        return "edge_artifact"

    # Reject small corner logos / channel watermarks tucked into extreme corners (keeps centered top subtitles)
    if (nx2 < 0.28 or nx1 > 0.72) and bw < 0.26 and ((ny1 < 0.15 and ny2 <= 0.32 and bh < 0.35) or ny1 > 0.85) and len(norm) <= 14:
        return "corner_watermark"

    # Reject giant full-height scene overlays only if narrow
    box_px_h = bh * roi_h
    if full_frame_h > 0 and box_px_h > full_frame_h * 0.45 and bw < 0.18 and len(norm) <= 3:
        return "oversized_banner"

    # Reject tiny 1-2 char edge UI artifacts on extreme left/right borders
    if (cx < 0.04 or cx > 0.96) and bw < 0.08 and len(norm) <= 2:
        return "edge_artifact"

    return None


def _is_probable_subtitle_box(
    box: Tuple[float, float, float, float],
    text: str,
    score: float,
    roi_h: int,
    full_frame_h: int,
) -> bool:
    return _box_reject_reason(box, text, score, roi_h, full_frame_h) is None


def _group_vertical_latin_boxes(
    raw_items: List[Tuple[Tuple[float, float, float, float], str, float]],
) -> List[Tuple[Tuple[float, float, float, float], str, float]]:
    """
    Merge vertically stacked single-character Latin boxes along the same X-axis
    (e.g. V / E / R / T / I / C / A / L) into one vertical word box before filtering,
    without touching CJK characters or mis-aligned random noise.
    """
    single_latin: List[int] = []
    for i, (box, txt, sc) in enumerate(raw_items):
        norm = _normalize_ocr_text(txt)
        if len(norm) == 1 and norm.isascii() and norm.isalpha() and float(sc) >= 0.45:
            single_latin.append(i)
    if len(single_latin) < 3:
        return raw_items

    used: set[int] = set()
    merged_groups: List[Tuple[Tuple[float, float, float, float], str, float]] = []
    sorted_idx = sorted(single_latin, key=lambda idx: ((raw_items[idx][0][1] + raw_items[idx][0][3]) / 2.0, raw_items[idx][0][0]))

    for seed in sorted_idx:
        if seed in used:
            continue
        sbox = raw_items[seed][0]
        scx = (sbox[0] + sbox[2]) / 2.0
        sbw = max(0.005, sbox[2] - sbox[0])
        col = [seed]
        for cand in sorted_idx:
            if cand == seed or cand in used:
                continue
            cbox = raw_items[cand][0]
            ccx = (cbox[0] + cbox[2]) / 2.0
            cbw = max(0.005, cbox[2] - cbox[0])
            tol_x = max(0.035, 0.85 * max(sbw, cbw))
            if abs(ccx - scx) <= tol_x:
                prev_box = raw_items[col[-1]][0]
                gap_y = cbox[1] - prev_box[3]
                avg_h = ((prev_box[3] - prev_box[1]) + (cbox[3] - cbox[1])) / 2.0
                if -0.01 <= gap_y <= max(0.08, avg_h * 2.4):
                    col.append(cand)
        if len(col) >= 3:
            for idx in col:
                used.add(idx)
            ux1 = min(raw_items[i][0][0] for i in col)
            uy1 = min(raw_items[i][0][1] for i in col)
            ux2 = max(raw_items[i][0][2] for i in col)
            uy2 = max(raw_items[i][0][3] for i in col)
            word = "".join(_normalize_ocr_text(raw_items[i][1]) for i in col)
            avg_sc = sum(float(raw_items[i][2]) for i in col) / len(col)
            merged_groups.append(((ux1, uy1, ux2, uy2), word, avg_sc))

    if not used:
        return raw_items
    out = [item for i, item in enumerate(raw_items) if i not in used]
    out.extend(merged_groups)
    return out


def _extract_subtitle_text_with_stats(
    engine,
    roi_bgr: np.ndarray,
    full_frame_h: int,
) -> Tuple[
    str,
    Optional[Tuple[int, int, int, int]],
    Optional[Tuple[float, float, float, float]],
    List[str],
    List[float],
    Dict[str, int],
    int,
]:
    roi_h = roi_bgr.shape[0]
    raw_items = _group_vertical_latin_boxes(_extract_ocr_items_with_boxes(engine, roi_bgr))
    kept: List[Tuple[Tuple[float, float, float, float], str, float]] = []
    raw_texts: List[str] = []
    rejects: Dict[str, int] = {}

    for box, txt, score in raw_items:
        raw_texts.append(f"{txt} ({score:.2f})")
        reason = _box_reject_reason(box, txt, score, roi_h, full_frame_h)
        if reason is None:
            kept.append((box, _normalize_ocr_text(txt), float(score)))
        else:
            rejects[reason] = rejects.get(reason, 0) + 1

    if not kept:
        return "", None, None, raw_texts, [], rejects, len(raw_items)

    # Filter out stray background/texture outliers when a frame clearly has real bottom/centered CJK subtitle(s)
    cjk_bottom = [
        (b, t, sc)
        for b, t, sc in kept
        if len(_CJK_RE.findall(t)) >= 2 and ((b[1] + b[3]) / 2.0) >= 0.55 and sc >= 0.90
    ]
    if cjk_bottom and len(kept) > len(cjk_bottom):
        bot_min_y = min(b[1] for b, _, _ in cjk_bottom)
        filtered_kept: List[Tuple[Tuple[float, float, float, float], str, float]] = []
        for b, t, sc in kept:
            cjk_cnt = len(_CJK_RE.findall(t))
            cy = (b[1] + b[3]) / 2.0
            is_short_latin_outlier = (cjk_cnt == 0 and len(t.split()) == 1 and len(t) <= 10)
            is_upper_prop_outlier = (cy < bot_min_y - 0.14 and (sc < 0.95 or len(t) <= 5))
            if is_short_latin_outlier or is_upper_prop_outlier:
                rejects["stray_prefix_outlier"] = rejects.get("stray_prefix_outlier", 0) + 1
                continue
            filtered_kept.append((b, t, sc))
        if filtered_kept:
            kept = filtered_kept

    # Sort strictly top-to-bottom by exact vertical center, grouping same row only on real vertical overlap
    kept.sort(key=lambda item: ((item[0][1] + item[0][3]) / 2.0, item[0][0]))
    lines_out: List[str] = []
    cur_box: Optional[Tuple[float, float, float, float]] = None
    cur_row: List[Tuple[float, str]] = []
    for box, txt, _sc in kept:
        if cur_box is None:
            cur_row = [(box[0], txt)]
            cur_box = box
            continue
        ov_y = max(0.0, min(cur_box[3], box[3]) - max(cur_box[1], box[1]))
        h_cur = max(0.005, cur_box[3] - cur_box[1])
        h_new = max(0.005, box[3] - box[1])
        min_h = min(h_cur, h_new)
        max_h = max(h_cur, h_new)
        ov_x = max(0.0, min(cur_box[2], box[2]) - max(cur_box[0], box[0]))
        min_w = max(0.005, min(cur_box[2] - cur_box[0], box[2] - box[0]))
        if (ov_y / min_h >= 0.45) and (max_h / min_h <= 2.3) and (ov_x / min_w < 0.25):
            cur_row.append((box[0], txt))
            cur_box = (
                min(cur_box[0], box[0]),
                min(cur_box[1], box[1]),
                max(cur_box[2], box[2]),
                max(cur_box[3], box[3]),
            )
        else:
            cur_row.sort(key=lambda pair: pair[0])
            lines_out.append(_normalize_ocr_text(" ".join(t for _, t in cur_row)))
            cur_row = [(box[0], txt)]
            cur_box = box
    if cur_row:
        cur_row.sort(key=lambda pair: pair[0])
        lines_out.append(_normalize_ocr_text(" ".join(t for _, t in cur_row)))

    joined = "\n".join(ln for ln in lines_out if ln) if len(lines_out) > 1 else (lines_out[0] if lines_out else "")
    kept_scores = [sc for _, _, sc in kept]

    ux1 = min(b[0] for b, _, _ in kept)
    uy1 = min(b[1] for b, _, _ in kept)
    ux2 = max(b[2] for b, _, _ in kept)
    uy2 = max(b[3] for b, _, _ in kept)
    qbox = _quantize_qbox(ux1, uy1, ux2, uy2)
    return joined, qbox, (ux1, uy1, ux2, uy2), raw_texts, kept_scores, rejects, len(raw_items)


def _extract_subtitle_text_filtered(
    engine,
    roi_bgr: np.ndarray,
    full_frame_h: int,
) -> Tuple[str, Optional[Tuple[int, int, int, int]]]:
    joined, qbox, _ubox, _raw, _scores, _rej, _cnt = _extract_subtitle_text_with_stats(
        engine, roi_bgr, full_frame_h
    )
    return joined, qbox


def _extract_box_patch(roi_bgr: np.ndarray, norm_box: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = roi_bgr.shape[:2]
    nx1, ny1, nx2, ny2 = norm_box
    x1 = max(0, int((nx1 - 0.03) * w))
    y1 = max(0, int((ny1 - 0.04) * h))
    x2 = min(w, int((nx2 + 0.03) * w))
    y2 = min(h, int((ny2 + 0.04) * h))
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        crop = roi_bgr
    else:
        crop = roi_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (72, 24), interpolation=cv2.INTER_AREA)


def _compute_roi_signature(roi_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Compute edge + contrast signature of ROI so white, colored, outlined, shadowed,
    or semi-transparent-box subtitles are all detected reliably on frame transitions.
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (320, 96), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_16S, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_16S, 0, 1, ksize=3)
    edges = cv2.convertScaleAbs(cv2.addWeighted(np.abs(gx), 0.5, np.abs(gy), 0.5, 0))
    # Combine luminance & stroke edges into a compact change-detection thumbnail
    sig = cv2.addWeighted(small, 0.45, edges, 0.55, 0)
    edge_energy = float(np.mean(edges > 32))
    return sig, edge_energy


def _enhance_roi_for_ocr(roi_bgr: np.ndarray) -> np.ndarray:
    """Enhance contrast mildly for semi-transparent or outlined subtitles while keeping RGB clarity."""
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    cl = clahe.apply(l_chan)
    merged = cv2.merge((cl, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _drop_static_corner_observations(
    obs: List[Tuple[int, Tuple[float, float, float, float], str]],
) -> List[Tuple[float, float, float, float]]:
    """Remove static corner channel tags/logos that repeat across >=3 sampled frames while subtitles change."""
    if not obs:
        return []
    distinct_frames = len({f_idx for f_idx, _, _ in obs})
    corner_groups: List[Tuple[str, List[int]]] = []
    other_texts: set[str] = set()
    for idx, (f_idx, b, txt) in enumerate(obs):
        norm = _normalize_ocr_text(txt)
        is_corner = b[3] < 0.22 and (b[2] < 0.42 or b[0] > 0.58)
        if not is_corner:
            if norm:
                other_texts.add(norm.lower())
            continue
        placed = False
        for g_txt, g_idxs in corner_groups:
            if _text_similarity(g_txt, norm) >= 0.85:
                g_idxs.append(idx)
                placed = True
                break
        if not placed:
            corner_groups.append((norm, [idx]))

    drop_idxs: set[int] = set()
    if distinct_frames >= 3 and len(other_texts) >= 2:
        for _g_txt, g_idxs in corner_groups:
            hit_frames = len({obs[i][0] for i in g_idxs})
            if hit_frames >= max(3, int(distinct_frames * 0.5)):
                drop_idxs.update(g_idxs)

    return [obs[i][1] for i in range(len(obs)) if i not in drop_idxs]


def _cluster_probe_boxes_to_rois(boxes: List[Tuple[float, float, float, float]], roi_bottom_ratio: float) -> List[Dict[str, float]]:
    default_box = {
        "x": 0.0,
        "y": round(max(0.0, 1.0 - float(roi_bottom_ratio)), 3),
        "w": 1.0,
        "h": round(min(1.0, float(roi_bottom_ratio)), 3),
    }
    if not boxes:
        return [default_box]
    min_y = max(0.0, min(b[1] for b in boxes) - 0.05)
    if min_y >= max(0.0, 1.0 - max(0.32, float(roi_bottom_ratio))):
        return [default_box]

    clusters: List[List[Tuple[float, float, float, float]]] = []
    for b in sorted(boxes, key=lambda x: (x[1] + x[3]) / 2.0):
        placed = False
        bcy = (b[1] + b[3]) / 2.0
        for cl in clusters:
            cl_y1 = min(x[1] for x in cl)
            cl_y2 = max(x[3] for x in cl)
            # Keep bottom subtitle clusters strictly separated from upper scenery/props
            if (cl_y1 - 0.10) <= bcy <= (cl_y2 + 0.10) and max(cl_y2, b[3]) - min(cl_y1, b[1]) <= 0.34:
                cl.append(b)
                placed = True
                break
        if not placed:
            clusters.append([b])

    has_strong_bottom = any((sum((x[1] + x[3]) / 2.0 for x in cl) / len(cl)) >= 0.65 and len(cl) >= 2 for cl in clusters)
    out_boxes: List[Dict[str, float]] = []
    for cl in sorted(clusters, key=lambda c: len(c), reverse=True)[:3]:
        mean_cy = sum((x[1] + x[3]) / 2.0 for x in cl) / len(cl)
        # Drop isolated 1-frame upper props when a dominant bottom subtitle region exists
        if has_strong_bottom and mean_cy < 0.65 and len(cl) < 2:
            continue
        cy1 = max(0.0, min(x[1] for x in cl) - 0.04)
        cy2 = min(1.0, max(x[3] for x in cl) + 0.04)
        if has_strong_bottom and mean_cy >= 0.65:
            cy1 = max(0.65, cy1)
        cx1 = max(0.0, min(x[0] for x in cl) - 0.08)
        cx2 = min(1.0, max(x[2] for x in cl) + 0.08)
        if (cx2 - cx1) > 0.24:
            cx1, cx2 = 0.0, 1.0
        out_boxes.append(
            {
                "x": round(cx1, 3),
                "y": round(cy1, 3),
                "w": round(max(0.15, cx2 - cx1), 3),
                "h": round(max(0.12, cy2 - cy1), 3),
            }
        )
    return out_boxes or [default_box]


def detect_burned_in_subtitles_quick(
    video_path: Path,
    duration_seconds: float = 0.0,
    num_samples: int = 16,
    roi_bottom_ratio: float = 0.28,
) -> BurnedInProbeResult:
    """
    Sample frames across the entire video (4%..96%) to detect whether burned-in subtitles exist.
    Checks the bottom subtitle band first, then falls back to full-frame (center/top lyrics/captions)
    so middle/top subtitle videos are detected reliably while filtering static watermarks.
    """
    if not video_path.is_file():
        return BurnedInProbeResult(has_burned_in_subtitles=False)

    _configure_opencv_threads()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return BurnedInProbeResult(has_burned_in_subtitles=False)

    detections: List[Tuple[float, str, Optional[Tuple[int, int, int, int]], float]] = []
    distinct_texts: List[str] = []
    detected_boxes: List[Tuple[float, float, float, float]] = []
    checked = 0
    dur = 0.0

    try:
        engine = _get_rapidocr_engine()
        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = duration_seconds if duration_seconds > 0 else (total_frames / native_fps if total_frames > 0 else 0.0)
        if dur <= 0:
            return BurnedInProbeResult(has_burned_in_subtitles=False)

        n_samples = min(num_samples, max(3, int(round(dur * 2)))) if dur < 8.0 else num_samples
        sample_times = [dur * (0.04 + 0.92 * (i / max(1, n_samples - 1))) for i in range(n_samples)]

        for t_sec in sample_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            checked += 1
            h, w = frame.shape[:2]
            y0 = max(0, int(h * (1.0 - roi_bottom_ratio)))
            roi = frame[y0:h, 0:w]
            _, edge_energy = _compute_roi_signature(roi)
            if edge_energy < 0.002:
                continue

            txt, qbox, ubox, _raw, scores, _rej, _rc = _extract_subtitle_text_with_stats(engine, roi, h)
            if txt:
                avg_s = sum(scores) / len(scores) if scores else 0.85
                detections.append((t_sec, txt, qbox, avg_s))
                if ubox is not None:
                    detected_boxes.append(
                        (
                            ubox[0],
                            max(0.0, min(1.0, (y0 + ubox[1] * (h - y0)) / max(1, h))),
                            ubox[2],
                            max(0.0, min(1.0, (y0 + ubox[3] * (h - y0)) / max(1, h))),
                        )
                    )
                norm = _normalize_ocr_text(txt)
                if norm and not any(_text_similarity(norm, prev) >= 0.85 for prev in distinct_texts):
                    distinct_texts.append(norm)
                # Stop early once we have confirmed changing subtitle text (or >=1 hit on very short video)
                if (dur < 8.0 and len(detections) >= 1) or len(distinct_texts) >= 2:
                    break

        # Phase 2 fallback: check full frame on up to 8 spread timestamps for centered/upper lyrics or titles
        if len(distinct_texts) < 2 and dur >= 4.0:
            detections_full: List[Tuple[float, str, Optional[Tuple[int, int, int, int]], float]] = []
            distinct_full: List[str] = []
            raw_obs_full: List[Tuple[int, Tuple[float, float, float, float], str]] = []
            per_frame_items: List[Tuple[float, List[Tuple[Tuple[float, float, float, float], str, float]]]] = []
            ff_times = [dur * (0.04 + 0.88 * (i / 7.0)) for i in range(8)]
            for f_i, t_sec in enumerate(ff_times):
                cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                h, w = frame.shape[:2]
                raw_items = _group_vertical_latin_boxes(_extract_ocr_items_with_boxes(engine, frame))
                kept_items = [
                    (box, _normalize_ocr_text(txt), float(sc))
                    for box, txt, sc in raw_items
                    if _box_reject_reason(box, txt, sc, h, h) is None and _normalize_ocr_text(txt)
                ]
                if kept_items:
                    per_frame_items.append((t_sec, kept_items))
                    for box, ntxt, _sc in kept_items:
                        raw_obs_full.append((f_i, box, ntxt))

            kept_box_set = set(_drop_static_corner_observations(raw_obs_full))
            boxes_full = _drop_static_corner_observations(raw_obs_full)
            for t_sec, k_items in per_frame_items:
                valid_frame_items = [it for it in k_items if it[0] in kept_box_set] if boxes_full else k_items
                if not valid_frame_items:
                    continue
                valid_frame_items.sort(key=lambda it: ((it[0][1] + it[0][3]) / 2.0, it[0][0]))
                txt = "\n".join(it[1] for it in valid_frame_items)
                avg_s = sum(it[2] for it in valid_frame_items) / len(valid_frame_items)
                ux1 = min(it[0][0] for it in valid_frame_items)
                uy1 = min(it[0][1] for it in valid_frame_items)
                ux2 = max(it[0][2] for it in valid_frame_items)
                uy2 = max(it[0][3] for it in valid_frame_items)
                qbox = _quantize_qbox(ux1, uy1, ux2, uy2)
                detections_full.append((t_sec, txt, qbox, avg_s))
                norm = _normalize_ocr_text(txt)
                if norm and not any(_text_similarity(norm, prev) >= 0.85 for prev in distinct_full):
                    distinct_full.append(norm)
            if len(distinct_full) > len(distinct_texts):
                detections = detections_full
                distinct_texts = distinct_full
                detected_boxes = boxes_full
                checked = max(checked, len(ff_times))
    finally:
        cap.release()

    if not detections:
        return BurnedInProbeResult(has_burned_in_subtitles=False, checked_frames=checked, confidence_level="none", ocr_status="not_run")

    # Filter out persistent static watermark if video >= 15s and identical short text/box never changes
    if dur >= 15.0 and len(detections) >= max(4, int(checked * 0.75)):
        first_txt = detections[0][1]
        first_box = detections[0][2]
        all_same = all(_text_similarity(first_txt, d[1]) >= 0.90 and d[2] == first_box for d in detections)
        if all_same and len(first_txt) <= 22:
            return BurnedInProbeResult(has_burned_in_subtitles=False, checked_frames=checked, confidence_level="none", ocr_status="not_run")

    unique_samples: List[str] = []
    for _, txt, _, _ in detections:
        single = _normalize_ocr_text(txt)
        if single and not any(_text_similarity(single, prev) >= 0.85 for prev in unique_samples):
            unique_samples.append(single)

    avg_conf = round(sum(d[3] for d in detections) / len(detections), 3)
    min_hits = 1 if dur < 8.0 else 2
    has_burned = len(detections) >= min_hits
    if not has_burned:
        conf_level = "low"
    elif len(detections) >= 3 or avg_conf >= 0.78:
        conf_level = "high"
    else:
        conf_level = "medium"

    roi_clusters = _cluster_probe_boxes_to_rois(detected_boxes, roi_bottom_ratio) if has_burned else []

    return BurnedInProbeResult(
        has_burned_in_subtitles=has_burned,
        sample_texts=unique_samples[:5],
        hit_frames=len(detections),
        checked_frames=checked,
        avg_confidence=avg_conf,
        confidence_level=conf_level,
        ocr_status="detected" if has_burned else "not_run",
        detected_roi_boxes=roi_clusters,
    )


def compute_missing_intervals(
    cues: List[SubtitleCue],
    start_seconds: float,
    end_seconds: float,
    min_gap_seconds: float = 4.0,
) -> Tuple[float, List[Dict[str, float]], bool]:
    """Compute subtitle time coverage ratio and uncovered intervals >= min_gap_seconds."""
    total_dur = max(0.0, float(end_seconds) - float(start_seconds))
    if total_dur <= 0.1 or not cues:
        missing = (
            [{"start_seconds": round(start_seconds, 2), "end_seconds": round(end_seconds, 2), "duration_seconds": round(total_dur, 2)}]
            if total_dur >= min_gap_seconds
            else []
        )
        return 0.0, missing, True

    intervals = sorted(
        [(max(start_seconds, c.start_seconds), min(end_seconds, c.end_seconds)) for c in cues if c.end_seconds > c.start_seconds]
    )
    merged_iv: List[Tuple[float, float]] = []
    for st, en in intervals:
        if not merged_iv or st > merged_iv[-1][1] + 0.5:
            merged_iv.append((st, en))
        else:
            merged_iv[-1] = (merged_iv[-1][0], max(merged_iv[-1][1], en))

    covered = sum(en - st for st, en in merged_iv)
    coverage_ratio = round(min(1.0, max(0.0, covered / total_dur)), 3)

    missing_list: List[Dict[str, float]] = []
    cursor = float(start_seconds)
    for st, en in merged_iv:
        if st - cursor >= min_gap_seconds:
            missing_list.append(
                {
                    "start_seconds": round(cursor, 2),
                    "end_seconds": round(st, 2),
                    "duration_seconds": round(st - cursor, 2),
                }
            )
        cursor = max(cursor, en)
    if end_seconds - cursor >= min_gap_seconds:
        missing_list.append(
            {
                "start_seconds": round(cursor, 2),
                "end_seconds": round(end_seconds, 2),
                "duration_seconds": round(end_seconds - cursor, 2),
            }
        )

    uncertain = len(cues) == 0 or (total_dur >= 20.0 and coverage_ratio < 0.15)
    return coverage_ratio, missing_list, uncertain


def _auto_detect_roi_boxes(
    cap: cv2.VideoCapture,
    win_start: float,
    win_end: float,
    engine,
    roi_bottom_ratio: float,
) -> List[Dict[str, float]]:
    """Sample frames across the window on full frame and cluster independent top/middle/bottom/vertical ROI regions."""
    default_box = {
        "x": 0.0,
        "y": round(max(0.0, 1.0 - float(roi_bottom_ratio)), 3),
        "w": 1.0,
        "h": round(min(1.0, float(roi_bottom_ratio)), 3),
    }
    if engine is None or win_end <= win_start:
        return [default_box]

    dur = win_end - win_start
    n_probes = min(16, max(6, int(round(dur / 1.4))))
    times = [win_start + dur * (0.04 + 0.92 * (i / max(1, n_probes - 1))) for i in range(n_probes)]
    obs_boxes: List[Tuple[int, Tuple[float, float, float, float], str]] = []
    prev_probe_sig: Optional[np.ndarray] = None

    for f_i, ts in enumerate(times):
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        p_sig, p_edge = _compute_roi_signature(fr)
        if p_edge <= 0.0005:
            continue
        if prev_probe_sig is not None:
            p_abs = np.abs(p_sig.astype(np.int16) - prev_probe_sig.astype(np.int16))
            if float(np.mean(p_abs > 22)) < 0.0025:
                continue
        prev_probe_sig = p_sig
        fh, _fw = fr.shape[:2]
        raw_items = _group_vertical_latin_boxes(_extract_ocr_items_with_boxes(engine, fr))
        for box, txt, sc in raw_items:
            if _box_reject_reason(box, txt, sc, fh, fh) is None:
                obs_boxes.append((f_i, box, txt))

    boxes = _drop_static_corner_observations(obs_boxes)
    if not boxes:
        return [default_box]

    return _cluster_probe_boxes_to_rois(boxes, roi_bottom_ratio)


def _auto_detect_roi_box(
    cap: cv2.VideoCapture,
    win_start: float,
    win_end: float,
    engine,
    roi_bottom_ratio: float,
) -> Dict[str, float]:
    boxes = _auto_detect_roi_boxes(cap, win_start, win_end, engine, roi_bottom_ratio)
    if len(boxes) == 1:
        return boxes[0]
    min_x = min(b["x"] for b in boxes)
    min_y = min(b["y"] for b in boxes)
    max_x = max(b["x"] + b["w"] for b in boxes)
    max_y = max(b["y"] + b["h"] for b in boxes)
    return {
        "x": round(min_x, 3),
        "y": round(min_y, 3),
        "w": round(max(0.15, max_x - min_x), 3),
        "h": round(max(0.12, max_y - min_y), 3),
    }


def _collapsed_alnum(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text or "").lower() if ch.isalnum())


def _is_same_or_partial_cue(prev_text: str, cur_text: str, *, had_gap: bool = False) -> bool:
    sim = _text_similarity(prev_text, cur_text)
    if sim >= (0.86 if had_gap else 0.80):
        return True
    ca = _collapsed_alnum(prev_text)
    cb = _collapsed_alnum(cur_text)
    if ca and cb:
        csim = difflib.SequenceMatcher(None, ca, cb).ratio()
        if csim >= (0.88 if had_gap else 0.82):
            return True
        if len(ca) >= 6 and len(cb) >= 6 and (ca in cb or cb in ca):
            cratio = min(len(ca), len(cb)) / max(len(ca), len(cb))
            if cratio >= (0.72 if had_gap else 0.55):
                return True
    if had_gap:
        return False
    na = _normalize_ocr_text(prev_text).lower()
    nb = _normalize_ocr_text(cur_text).lower()
    if len(na) >= 4 and len(nb) >= 4 and (na in nb or nb in na):
        ratio = min(len(na), len(nb)) / max(len(na), len(nb))
        return ratio >= 0.55
    return False


def _pick_cleaner_cue_text(a: str, b: str) -> str:
    """Keep the cleaner/more complete OCR text without adopting spurious 1-token noise prefixes."""
    la = [ln.strip() for ln in _normalize_ocr_text(a).splitlines() if ln.strip()]
    lb = [ln.strip() for ln in _normalize_ocr_text(b).splitlines() if ln.strip()]
    if len(la) > 1 and lb and _is_same_or_partial_cue("\n".join(la[1:]), b):
        if len(_collapsed_alnum(la[0])) <= 8 and (not any(ch.islower() for ch in la[0]) or la[0].isascii()):
            return b
    if len(lb) > 1 and la and _is_same_or_partial_cue(a, "\n".join(lb[1:])):
        if len(_collapsed_alnum(lb[0])) <= 8 and (not any(ch.islower() for ch in lb[0]) or lb[0].isascii()):
            return a
    return b if len(b) > len(a) else a


def extract_burned_in_subtitles_ocr_with_report(
    video_path: Path,
    sample_fps: Optional[float] = None,
    roi_bottom_ratio: float = 0.28,
    start_seconds: float = 0.0,
    end_seconds: Optional[float] = None,
    return_relative_timestamps: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    sample_interval_seconds: Optional[float] = None,
    stats_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ocr_mode: str = "balanced",
    roi_box: Optional[Dict[str, float]] = None,
    roi_boxes: Optional[List[Dict[str, float]]] = None,
    auto_detect_region: bool = True,
    partial_cues_cb: Optional[Callable[[List[SubtitleCue], float], None]] = None,
    resume_from_seconds: Optional[float] = None,
) -> Tuple[List[SubtitleCue], OcrExtractionReport]:
    """
    Extract burned-in subtitles with configurable modes (fast=1 FPS, balanced=2 FPS, accurate=4 FPS),
    custom or auto-detected subtitle ROI (supporting bottom, middle, top, vertical & dual positions),
    scene-cut sensitivity, duplicate-frame skipping, adaptive empty backoff, and live telemetry.
    """
    t0_wall = time.time()
    cpu_t0 = time.process_time()
    if not video_path.is_file():
        raise OcrProcessingError(f"Không tìm thấy video để chạy OCR: {video_path.name}")

    _configure_opencv_threads()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OcrProcessingError("OpenCV không thể mở file video để quét OCR.")

    rapid_engine = _get_rapidocr_engine()

    mode_key = ocr_mode if ocr_mode in OCR_MODE_PRESETS else "balanced"
    preset = OCR_MODE_PRESETS[mode_key]

    if sample_interval_seconds is not None:
        base_interval = float(sample_interval_seconds)
    elif sample_fps is not None:
        base_interval = 1.0 / max(0.2, min(6.0, float(sample_fps)))
    else:
        base_interval = 1.0 / float(preset["fps"])
    base_interval = max(0.2, min(5.0, base_interval))
    effective_fps = round(1.0 / base_interval, 3)

    report = OcrExtractionReport(
        ocr_mode=mode_key,
        roi_bottom_ratio=round(float(roi_bottom_ratio), 3),
        sample_fps=effective_fps,
        sample_interval_seconds=round(base_interval, 2),
    )

    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if native_fps <= 0.1:
            native_fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        full_duration = total_frames / native_fps if total_frames > 0 else 0.0
        win_start = max(0.0, float(start_seconds))
        win_end = min(full_duration, float(end_seconds)) if (end_seconds is not None and full_duration > 0) else (float(end_seconds) if end_seconds is not None else full_duration)
        win_duration = max(0.5, (win_end - win_start) if win_end > win_start else full_duration)
        report.frames_total_video = total_frames

        def _norm_box(b: Dict[str, float]) -> Dict[str, float]:
            return {
                "x": round(max(0.0, min(0.95, float(b["x"]))), 3),
                "y": round(max(0.0, min(0.95, float(b["y"]))), 3),
                "w": round(max(0.05, min(1.0, float(b["w"]))), 3),
                "h": round(max(0.05, min(1.0, float(b["h"]))), 3),
            }

        eff_roi_boxes: List[Dict[str, float]] = []
        if roi_boxes:
            for rb in roi_boxes:
                if isinstance(rb, dict) and {"x", "y", "w", "h"}.issubset(rb.keys()):
                    eff_roi_boxes.append(_norm_box(rb))
        if not eff_roi_boxes and roi_box and isinstance(roi_box, dict) and {"x", "y", "w", "h"}.issubset(roi_box.keys()):
            eff_roi_boxes = [_norm_box(roi_box)]
        if not eff_roi_boxes and auto_detect_region and rapid_engine is not None:
            eff_roi_boxes = _auto_detect_roi_boxes(cap, win_start, win_end, rapid_engine, roi_bottom_ratio)
        if not eff_roi_boxes:
            eff_roi_boxes = [
                {
                    "x": 0.0,
                    "y": round(max(0.0, 1.0 - float(roi_bottom_ratio)), 3),
                    "w": 1.0,
                    "h": round(min(1.0, float(roi_bottom_ratio)), 3),
                }
            ]

        if len(eff_roi_boxes) == 1:
            eff_roi_box = eff_roi_boxes[0]
        else:
            ux1 = min(b["x"] for b in eff_roi_boxes)
            uy1 = min(b["y"] for b in eff_roi_boxes)
            ux2 = max(b["x"] + b["w"] for b in eff_roi_boxes)
            uy2 = max(b["y"] + b["h"] for b in eff_roi_boxes)
            eff_roi_box = {
                "x": round(ux1, 3),
                "y": round(uy1, 3),
                "w": round(max(0.05, ux2 - ux1), 3),
                "h": round(max(0.05, uy2 - uy1), 3),
            }
        report.roi_box_used = eff_roi_box

        def _crop_box(frame_bgr: np.ndarray, box_dict: Dict[str, float]) -> Tuple[np.ndarray, List[int]]:
            fh, fw = frame_bgr.shape[:2]
            rx0 = max(0, min(fw - 8, int(box_dict["x"] * fw)))
            ry0 = max(0, min(fh - 8, int(box_dict["y"] * fh)))
            rx1 = max(rx0 + 8, min(fw, int((box_dict["x"] + box_dict["w"]) * fw)))
            ry1 = max(ry0 + 8, min(fh, int((box_dict["y"] + box_dict["h"]) * fh)))
            return frame_bgr[ry0:ry1, rx0:rx1], [rx0, ry0, rx1, ry1]

        def _crop_roi(frame_bgr: np.ndarray) -> Tuple[np.ndarray, List[int]]:
            return _crop_box(frame_bgr, eff_roi_box)

        def _run_ocr_on_frame(frame_bgr: np.ndarray) -> Tuple[str, Optional[Tuple[int, int, int, int]], Optional[Tuple[float, float, float, float]], List[str], List[float], Dict[str, int], int, Optional[str]]:
            fh, fw = frame_bgr.shape[:2]
            if rapid_engine is not None:
                if len(eff_roi_boxes) == 1:
                    f_roi, _ = _crop_roi(frame_bgr)
                    try:
                        res = _extract_subtitle_text_with_stats(rapid_engine, f_roi, fh)
                        return (*res, None)
                    except OcrImageProcessingError as exc:
                        return "", None, None, [], [], {}, 0, str(exc)
                # Multi-ROI scan: evaluate each independent region top-to-bottom and combine
                sorted_rois = sorted(eff_roi_boxes, key=lambda b: (b["y"], b["x"]))
                all_lines: List[str] = []
                all_raw: List[str] = []
                all_scores: List[float] = []
                all_rej: Dict[str, int] = {}
                total_raw = 0
                agg_vx1, agg_vy1, agg_vx2, agg_vy2 = 1.0, 1.0, 0.0, 0.0
                has_box = False
                for rb in sorted_rois:
                    sub_roi, _ = _crop_box(frame_bgr, rb)
                    try:
                        t_r, _qb, ub_r, rt_r, sc_r, rj_r, rc_r = _extract_subtitle_text_with_stats(rapid_engine, sub_roi, fh)
                    except OcrImageProcessingError as exc:
                        return "", None, None, [], [], {}, 0, str(exc)
                    total_raw += rc_r
                    all_raw.extend(rt_r)
                    all_scores.extend(sc_r)
                    for k, v in rj_r.items():
                        all_rej[k] = all_rej.get(k, 0) + v
                    if t_r:
                        all_lines.append(t_r)
                        if ub_r is not None:
                            bx1 = rb["x"] + ub_r[0] * rb["w"]
                            by1 = rb["y"] + ub_r[1] * rb["h"]
                            bx2 = rb["x"] + ub_r[2] * rb["w"]
                            by2 = rb["y"] + ub_r[3] * rb["h"]
                            agg_vx1 = min(agg_vx1, bx1)
                            agg_vy1 = min(agg_vy1, by1)
                            agg_vx2 = max(agg_vx2, bx2)
                            agg_vy2 = max(agg_vy2, by2)
                            has_box = True
                joined_multi = "\n".join(all_lines) if len(all_lines) > 1 else (all_lines[0] if all_lines else "")
                m_ubox = None
                m_qbox = None
                if has_box:
                    rux1 = max(0.0, min(1.0, (agg_vx1 - eff_roi_box["x"]) / max(0.05, eff_roi_box["w"])))
                    ruy1 = max(0.0, min(1.0, (agg_vy1 - eff_roi_box["y"]) / max(0.05, eff_roi_box["h"])))
                    rux2 = max(rux1 + 0.01, min(1.0, (agg_vx2 - eff_roi_box["x"]) / max(0.05, eff_roi_box["w"])))
                    ruy2 = max(ruy1 + 0.01, min(1.0, (agg_vy2 - eff_roi_box["y"]) / max(0.05, eff_roi_box["h"])))
                    m_ubox = (rux1, ruy1, rux2, ruy2)
                    m_qbox = _quantize_qbox(rux1, ruy1, rux2, ruy2)
                return joined_multi, m_qbox, m_ubox, all_raw, all_scores, all_rej, total_raw, None
            return "", None, None, [], [], {}, 0, None

        scan_start = (
            max(win_start, float(resume_from_seconds))
            if resume_from_seconds is not None and float(resume_from_seconds) > win_start
            else win_start
        )
        if scan_start > 0.0:
            cap.set(cv2.CAP_PROP_POS_MSEC, scan_start * 1000.0)
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        prev_sig: Optional[np.ndarray] = None
        active_box_patch: Optional[np.ndarray] = None
        active_ubox: Optional[Tuple[float, float, float, float]] = None
        last_full_ocr_t: float = -999.0

        raw_spans: List[Tuple[float, float, str, Optional[Tuple[int, int, int, int]], List[float]]] = []
        active_start: Optional[float] = None
        active_last_seen_t: float = 0.0
        active_text = ""
        active_qbox: Optional[Tuple[int, int, int, int]] = None
        active_scores: List[float] = []

        consecutive_empty = 0
        active_empty_streak = 0
        active_first_empty_t: Optional[float] = None
        current_interval_sec = base_interval
        prev_checked_t: Optional[float] = None
        max_bridge_gap = max(0.35, base_interval * 1.1)

        start_frame_est = int(round(scan_start * native_fps))
        local_idx = 0
        next_sample_local_idx = 0
        backoff_mid_idx = -1
        step_mid_idx = -1
        recent_mid_frames: deque[Tuple[float, np.ndarray]] = deque(maxlen=4)
        last_t = scan_start
        debug_samples: List[Dict[str, Any]] = []
        last_progress_emit_t = 0.0
        last_partial_emit_t = 0.0
        last_partial_span_count = 0
        was_cancelled = False

        def _qbox_to_video_bbox(qb: Optional[Tuple[int, int, int, int]]) -> Tuple[Optional[Dict[str, float]], str]:
            if not qb or len(qb) != 4:
                return None, ("top" if eff_roi_box["y"] + eff_roi_box["h"] / 2.0 < 0.36 else ("middle" if eff_roi_box["y"] + eff_roi_box["h"] / 2.0 < 0.64 else "bottom"))
            ux1 = max(0.0, min(1.0, qb[0] / float(_QBOX_SCALE)))
            uy1 = max(0.0, min(1.0, qb[1] / float(_QBOX_SCALE)))
            ux2 = max(ux1 + 0.02, min(1.0, qb[2] / float(_QBOX_SCALE)))
            uy2 = max(uy1 + 0.02, min(1.0, qb[3] / float(_QBOX_SCALE)))
            bleed_x = 0.008
            bleed_y = 0.004
            vx1 = max(0.0, min(0.98, eff_roi_box["x"] + ux1 * eff_roi_box["w"] - bleed_x))
            vy1 = max(0.0, min(0.98, eff_roi_box["y"] + uy1 * eff_roi_box["h"] - bleed_y))
            vx2 = max(vx1 + 0.02, min(1.0, eff_roi_box["x"] + ux2 * eff_roi_box["w"] + bleed_x))
            vy2 = max(vy1 + 0.02, min(1.0, eff_roi_box["y"] + uy2 * eff_roi_box["h"] + bleed_y))
            bbox = {
                "x": round(vx1, 4),
                "y": round(vy1, 4),
                "w": round(vx2 - vx1, 4),
                "h": round(vy2 - vy1, 4),
            }
            cy = vy1 + (vy2 - vy1) / 2.0
            reg = "top" if cy < 0.36 else ("middle" if cy < 0.64 else "bottom")
            return bbox, reg

        def _build_cues_from_spans(spans_in: List[Tuple[float, float, str, Optional[Tuple[int, int, int, int]], List[float]]], track_rejects: bool = False) -> Tuple[List[SubtitleCue], float]:
            # Detect persistent corner/channel watermark lines that leak into multiple spans (e.g. full-frame scan)
            persistent_top_lines: List[str] = []
            if len(spans_in) >= 4:
                top_line_clusters: List[Tuple[str, float, int, bool]] = []  # (rep_txt, total_dur, count, had_other_lines)
                other_distinct_lines: set[str] = set()
                for st_s, en_s, txt_s, qb_s, _sc_s in spans_in:
                    lines_s = [ln.strip() for ln in _normalize_ocr_text(txt_s).splitlines() if ln.strip()]
                    if not lines_s:
                        continue
                    bb_s, _ = _qbox_to_video_bbox(qb_s)
                    in_top_edge = bb_s is not None and bb_s["y"] <= 0.20 and (len(lines_s) > 1 or (bb_s["x"] + bb_s["w"] <= 0.48 or bb_s["x"] >= 0.52))
                    first_ln = lines_s[0]
                    for ol in lines_s[1:]:
                        other_distinct_lines.add(ol.lower())
                    if not in_top_edge or len(first_ln) > 32:
                        continue
                    dur_s = max(0.0, en_s - st_s)
                    placed = False
                    for ci, (rep, td, cnt, had_oth) in enumerate(top_line_clusters):
                        if _text_similarity(rep, first_ln) >= 0.65:
                            top_line_clusters[ci] = (rep, td + dur_s, cnt + 1, had_oth or len(lines_s) > 1)
                            placed = True
                            break
                    if not placed:
                        top_line_clusters.append((first_ln, dur_s, 1, len(lines_s) > 1))
                for rep, td, cnt, had_oth in top_line_clusters:
                    if cnt >= 4 and (had_oth or len(other_distinct_lines) >= 2) and td >= max(8.0, win_duration * 0.15):
                        persistent_top_lines.append(rep)

            filtered_spans: List[Tuple[float, float, str, float, Optional[Dict[str, float]], str]] = []
            for start, end, text, qb, scores in spans_in:
                cleaned = _normalize_ocr_text(text)
                if persistent_top_lines and cleaned:
                    kept_lines = [
                        ln for ln in cleaned.splitlines()
                        if not any(_text_similarity(ln, pl) >= 0.65 for pl in persistent_top_lines)
                    ]
                    cleaned = "\n".join(kept_lines).strip()
                if not cleaned or end <= start:
                    continue
                span_dur = end - start
                avg_sc = round(sum(scores) / len(scores), 3) if scores else 0.85
                # Drop isolated single-frame tiny texture hallucinations (e.g. 1-2 chars flashing for <=0.35s)
                if len(scores) <= 2 and span_dur <= 0.35 and (len(cleaned) <= 2 or (len(cleaned) <= 3 and avg_sc < 0.88)):
                    if track_rejects:
                        report.filtered_out += 1
                        report.rejection_reasons["single_frame_noise"] = report.rejection_reasons.get("single_frame_noise", 0) + 1
                    continue
                if win_duration >= 60.0 and span_dur > max(45.0, win_duration * 0.82) and len(cleaned) <= 28:
                    if track_rejects:
                        report.filtered_out += 1
                        report.rejection_reasons["static_watermark"] = report.rejection_reasons.get("static_watermark", 0) + 1
                    continue
                bbox_dict, reg_id = _qbox_to_video_bbox(qb)
                if (
                    reg_id == "top"
                    and span_dur <= 0.35
                    and len(scores) <= 1
                    and len(cleaned.split()) == 1
                    and len(cleaned) <= 8
                    and cleaned.isupper()
                    and not any(p in cleaned for p in ".?!,:")
                ):
                    if track_rejects:
                        report.filtered_out += 1
                        report.rejection_reasons["single_frame_noise"] = report.rejection_reasons.get("single_frame_noise", 0) + 1
                    continue
                filtered_spans.append((start, end, cleaned, avg_sc, bbox_dict, reg_id))

            built: List[SubtitleCue] = []
            base_offset = win_start if return_relative_timestamps else 0.0
            max_rel_end = max(0.5, (win_end - base_offset) if win_end > base_offset else win_duration)
            for start, end, cleaned, sc, bbox_dict, reg_id in filtered_spans:
                rel_start = round(max(0.0, start - base_offset), 3)
                rel_end = round(min(max_rel_end, max(rel_start + 0.25, end - base_offset)), 3)
                if rel_end <= rel_start:
                    rel_end = round(rel_start + 0.25, 3)
                if (
                    built
                    and (
                        _is_same_or_partial_cue(built[-1].original_text, cleaned, had_gap=False)
                        or _text_similarity(built[-1].original_text, cleaned) >= 0.80
                    )
                    and (rel_start - built[-1].end_seconds) <= 1.2
                ):
                    built[-1].end_seconds = round(max(built[-1].end_seconds, rel_end), 3)
                    built[-1].original_text = _pick_cleaner_cue_text(built[-1].original_text, cleaned)
                    if bbox_dict is not None:
                        if built[-1].bbox is not None:
                            pb = built[-1].bbox
                            pb_y1, pb_y2 = pb["y"], pb["y"] + pb["h"]
                            cb_y1, cb_y2 = bbox_dict["y"], bbox_dict["y"] + bbox_dict["h"]
                            v_gap = max(0.0, cb_y1 - pb_y2, pb_y1 - cb_y2)
                            ux1 = min(pb["x"], bbox_dict["x"])
                            uy1 = min(pb_y1, cb_y1)
                            ux2 = max(pb["x"] + pb["w"], bbox_dict["x"] + bbox_dict["w"])
                            uy2 = max(pb_y2, cb_y2)
                            union_h = uy2 - uy1
                            if v_gap <= 0.10 and union_h <= max(0.32, max(pb["h"], bbox_dict["h"]) * 1.65):
                                built[-1].bbox = {
                                    "x": round(ux1, 4),
                                    "y": round(uy1, 4),
                                    "w": round(max(0.02, ux2 - ux1), 4),
                                    "h": round(max(0.02, union_h), 4),
                                }
                            elif bbox_dict["h"] <= pb["h"] and (reg_id == "bottom" or bbox_dict["y"] >= pb["y"]):
                                built[-1].bbox = bbox_dict
                        else:
                            built[-1].bbox = bbox_dict
                        if built[-1].region_id == reg_id or reg_id == "bottom":
                            built[-1].region_id = reg_id
                    built[-1].confidence = round(((built[-1].confidence or sc) + sc) / 2.0, 3)
                else:
                    if built and built[-1].region_id == reg_id and rel_start < built[-1].end_seconds:
                        rel_start = round(built[-1].end_seconds + 0.02, 3)
                        if rel_end <= rel_start:
                            rel_end = round(rel_start + 0.35, 3)
                    built.append(
                        SubtitleCue(
                            start_seconds=rel_start,
                            end_seconds=rel_end,
                            original_text=cleaned,
                            confidence=sc,
                            region_id=reg_id,
                            bbox=bbox_dict,
                        )
                    )
            return built, max_rel_end

        def _get_buffered_mid_frame(target_t: float, max_diff_sec: float = 0.28) -> Optional[np.ndarray]:
            best_fr: Optional[np.ndarray] = None
            best_diff = max_diff_sec
            for bt, bfr in recent_mid_frames:
                d = abs(bt - target_t)
                if d <= best_diff:
                    best_diff = d
                    best_fr = bfr
            return best_fr

        def _flush_active(end_t: float) -> None:
            nonlocal active_start, active_text, active_qbox, active_scores, active_box_patch, active_ubox, active_empty_streak, active_first_empty_t
            if active_start is not None and active_text:
                bound_end_t = active_first_empty_t if (active_first_empty_t is not None and active_first_empty_t > active_last_seen_t) else end_t
                seg_end = active_last_seen_t + min(0.18, max(0.05, (bound_end_t - active_last_seen_t) * 0.45))
                if 0.18 < (bound_end_t - active_last_seen_t) <= 1.2:
                    mid_off_t = round((active_last_seen_t + bound_end_t) / 2.0, 3)
                    try:
                        mo_frame = _get_buffered_mid_frame(mid_off_t)
                        did_seek = False
                        if mo_frame is None:
                            did_seek = True
                            cap.set(cv2.CAP_PROP_POS_MSEC, mid_off_t * 1000.0)
                            ok_mo, mo_frame = cap.read()
                            if not ok_mo:
                                mo_frame = None
                        if mo_frame is not None:
                            mo_txt, _mqb, _mub, _mrt, _msc, _mrj, _mrc, _merr = _run_ocr_on_frame(mo_frame)
                            if mo_txt and _is_same_or_partial_cue(active_text, mo_txt):
                                seg_end = round((mid_off_t + bound_end_t) / 2.0, 3)
                        if did_seek:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_est + local_idx + 1)
                    except Exception:
                        pass
                seg_end = max(active_start + 0.25, min(bound_end_t, seg_end))
                raw_spans.append((active_start, round(seg_end, 3), active_text, active_qbox, list(active_scores)))
            active_start = None
            active_text = ""
            active_qbox = None
            active_scores = []
            active_box_patch = None
            active_ubox = None
            active_empty_streak = 0
            active_first_empty_t = None

        while True:
            if cancel_check and cancel_check():
                was_cancelled = True
                break

            if local_idx < next_sample_local_idx:
                if not cap.grab():
                    break
                need_mid_buf = local_idx == step_mid_idx
                need_bo_probe = local_idx == backoff_mid_idx and prev_sig is not None and not active_text
                # Decode midpoint frame sequentially once to avoid costly backward H.264 re-seeks later
                if need_mid_buf or need_bo_probe:
                    ok_m, mid_fr = cap.retrieve()
                    if ok_m and mid_fr is not None:
                        if need_mid_buf:
                            mid_est_t = round((start_frame_est + local_idx) / native_fps, 3)
                            recent_mid_frames.append((mid_est_t, mid_fr))
                        if need_bo_probe:
                            mid_roi, _ = _crop_roi(mid_fr)
                            m_sig, m_edge = _compute_roi_signature(mid_roi)
                            if m_edge > 0.0005:
                                m_abs = np.abs(m_sig.astype(np.int16) - prev_sig.astype(np.int16))
                                if float(np.mean(m_abs > 22)) >= 0.004:
                                    current_interval_sec = base_interval
                                    next_sample_local_idx = local_idx
                                    continue
                local_idx += 1
                continue

            if not cap.grab():
                break
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break

            frame_t_est = round((start_frame_est + local_idx) / native_fps, 3)
            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            pos_t = round(pos_msec / 1000.0, 3) if pos_msec and pos_msec > 0 else frame_t_est
            t_sec = pos_t if pos_t >= max(last_t + 0.01, frame_t_est - base_interval) else max(frame_t_est, round(last_t + base_interval * 0.5, 3))
            last_t = t_sec

            if end_seconds is not None and t_sec > win_end + 0.05:
                break

            report.frames_sampled += 1
            roi, roi_box = _crop_roi(frame)

            # 1. Active subtitle region tracking: only re-OCR when tracked text box AND full ROI stayed unchanged
            reused_active = False
            if active_text and active_ubox is not None and active_box_patch is not None and (t_sec - last_full_ocr_t) < 6.0:
                cur_patch = _extract_box_patch(roi, active_ubox)
                abs_d = np.abs(cur_patch.astype(np.int16) - active_box_patch.astype(np.int16))
                patch_diff = float(np.mean(abs_d) / 255.0)
                high_diff = float(np.mean(abs_d > 26))
                roi_changed_outside = False
                if prev_sig is not None:
                    sig_now, _ = _compute_roi_signature(roi)
                    stroke_now = float(np.mean(np.abs(sig_now.astype(np.int16) - prev_sig.astype(np.int16)) > 22))
                    if stroke_now >= 0.045:
                        roi_changed_outside = True
                if not roi_changed_outside and patch_diff < 0.036 and high_diff < 0.055:
                    reused_active = True
                    report.frames_reused_active_box += 1
                    report.frames_with_text += 1
                    consecutive_empty = 0
                    active_empty_streak = 0
                    active_first_empty_t = None
                    current_interval_sec = base_interval
                    active_last_seen_t = t_sec
                    active_box_patch = cur_patch
                    if len(debug_samples) < 40 and report.frames_reused_active_box <= 4:
                        debug_samples.append(
                            asdict(
                                OcrFrameDebug(
                                    timestamp=t_sec,
                                    roi_box=roi_box,
                                    raw_count=0,
                                    normalized_text=active_text,
                                    confidence=round(sum(active_scores) / len(active_scores), 3) if active_scores else 0.85,
                                    kept_count=1,
                                    status="reused",
                                )
                            )
                        )

            if not reused_active:
                sig, edge_energy = _compute_roi_signature(roi)
                changed = True
                if prev_sig is not None:
                    abs_sig = np.abs(sig.astype(np.int16) - prev_sig.astype(np.int16))
                    diff_ratio = float(np.mean(abs_sig) / 255.0)
                    stroke_change_ratio = float(np.mean(abs_sig > 22))
                    if diff_ratio >= 0.14:
                        consecutive_empty = 0
                        current_interval_sec = base_interval
                    if not active_text and diff_ratio < 0.015 and stroke_change_ratio < 0.0025:
                        changed = False

                if not changed:
                    report.frames_skipped_unchanged += 1
                    consecutive_empty += 1
                elif edge_energy <= 0.0005:
                    prev_sig = sig
                    report.frames_skipped_low_edge += 1
                    consecutive_empty += 1
                    if active_text:
                        if active_empty_streak == 0:
                            active_first_empty_t = t_sec
                        active_empty_streak += 1
                        if active_empty_streak >= 2 or (t_sec - active_last_seen_t) > max_bridge_gap:
                            _flush_active(t_sec)
                else:
                    prev_sig = sig
                    last_full_ocr_t = t_sec
                    report.frames_ocr_executed += 1

                    (
                        detected_text,
                        detected_qbox,
                        detected_ubox,
                        raw_texts,
                        kept_scores,
                        rej_map,
                        raw_cnt,
                        img_err,
                    ) = _run_ocr_on_frame(frame)

                    if img_err:
                        report.image_error_count += 1
                        if len(report.image_error_samples) < 8:
                            report.image_error_samples.append(f"t={t_sec:.2f}s: {img_err}")

                    report.raw_detections += raw_cnt
                    kept_cnt = len(kept_scores) if detected_text else 0
                    report.valid_detections += kept_cnt
                    for rkey, rcount in rej_map.items():
                        report.filtered_out += rcount
                        report.rejection_reasons[rkey] = report.rejection_reasons.get(rkey, 0) + rcount

                    if len(debug_samples) < 40 and (raw_cnt > 0 or img_err or len(debug_samples) < 8):
                        debug_samples.append(
                            asdict(
                                OcrFrameDebug(
                                    timestamp=t_sec,
                                    roi_box=roi_box,
                                    raw_count=raw_cnt,
                                    raw_texts=raw_texts[:4],
                                    normalized_text=detected_text,
                                    confidence=round(sum(kept_scores) / len(kept_scores), 3) if kept_scores else 0.0,
                                    kept_count=kept_cnt,
                                    status="kept" if detected_text else ("rejected" if raw_cnt > 0 else "empty"),
                                    reject_reasons=list(rej_map.keys()),
                                )
                            )
                        )

                    if detected_text:
                        report.frames_with_text += 1
                        consecutive_empty = 0

                        # Single midpoint onset refinement so 0.25-0.4s brief cues are never clipped
                        refined_start = t_sec
                        if active_start is None and prev_checked_t is not None and (t_sec - prev_checked_t) >= min(0.40, float(preset["midpoint_min_gap"])):
                            mid_t = round((prev_checked_t + t_sec) / 2.0, 3)
                            try:
                                mid_frame = _get_buffered_mid_frame(mid_t)
                                did_seek = False
                                if mid_frame is None:
                                    did_seek = True
                                    cap.set(cv2.CAP_PROP_POS_MSEC, mid_t * 1000.0)
                                    ok_m, mid_frame = cap.read()
                                    if not ok_m:
                                        mid_frame = None
                                if mid_frame is not None:
                                    report.frames_sampled += 1
                                    report.frames_ocr_executed += 1
                                    m_txt, m_qb, _m_ub, _m_rt, m_sc, _m_rj, m_rc, _m_err = _run_ocr_on_frame(mid_frame)
                                    report.raw_detections += m_rc
                                    if m_txt:
                                        report.frames_with_text += 1
                                        report.valid_detections += len(m_sc)
                                        if _is_same_or_partial_cue(m_txt, detected_text):
                                            refined_start = mid_t
                                            if len(m_txt) > len(detected_text):
                                                detected_text = m_txt
                                        else:
                                            # Capture brief preceding subtitle in gap so short subtitles are not missed
                                            raw_spans.append((mid_t, t_sec, m_txt, m_qb, list(m_sc)))
                                    else:
                                        report.frames_empty += 1
                                # Only restore decoder cursor when we actually had to seek backward
                                if did_seek:
                                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_est + local_idx + 1)
                            except Exception:
                                pass

                        current_interval_sec = base_interval
                        had_active_gap = active_empty_streak > 0
                        active_empty_streak = 0
                        active_first_empty_t = None
                        if active_start is None:
                            active_start = refined_start
                            active_last_seen_t = t_sec
                            active_text = detected_text
                            active_qbox = detected_qbox
                            active_ubox = detected_ubox
                            active_scores = list(kept_scores)
                            if detected_ubox is not None:
                                active_box_patch = _extract_box_patch(roi, detected_ubox)
                        elif _is_same_or_partial_cue(active_text, detected_text, had_gap=had_active_gap):
                            # Detect significant movement of the same subtitle box across frames (>10% video shift)
                            moved_far = False
                            if active_qbox is not None and detected_qbox is not None:
                                acx = (active_qbox[0] + active_qbox[2]) / float(_QBOX_SCALE * 2)
                                acy = (active_qbox[1] + active_qbox[3]) / float(_QBOX_SCALE * 2)
                                dcx = (detected_qbox[0] + detected_qbox[2]) / float(_QBOX_SCALE * 2)
                                dcy = (detected_qbox[1] + detected_qbox[3]) / float(_QBOX_SCALE * 2)
                                if (abs(dcx - acx) > 0.35 or abs(dcy - acy) > 0.35) and _text_similarity(active_text, detected_text) < 0.90:
                                    moved_far = True
                                else:
                                    # Expand outward cleanly across same continuous cue so horizontal edges never shrink
                                    active_qbox = (
                                        min(active_qbox[0], detected_qbox[0]),
                                        min(active_qbox[1], detected_qbox[1]),
                                        max(active_qbox[2], detected_qbox[2]),
                                        max(active_qbox[3], detected_qbox[3]),
                                    )
                            elif detected_qbox is not None:
                                active_qbox = detected_qbox
                            if moved_far:
                                _flush_active(t_sec)
                                active_start = refined_start
                                active_last_seen_t = t_sec
                                active_text = detected_text
                                active_qbox = detected_qbox
                                active_ubox = detected_ubox
                                active_scores = list(kept_scores)
                            else:
                                active_last_seen_t = t_sec
                                active_scores.extend(kept_scores)
                                active_text = _pick_cleaner_cue_text(active_text, detected_text)
                            if detected_ubox is not None:
                                active_ubox = detected_ubox
                                active_box_patch = _extract_box_patch(roi, detected_ubox)
                        else:
                            _flush_active(t_sec)
                            active_start = refined_start
                            active_last_seen_t = t_sec
                            active_text = detected_text
                            active_qbox = detected_qbox
                            active_ubox = detected_ubox
                            active_scores = list(kept_scores)
                            if detected_ubox is not None:
                                active_box_patch = _extract_box_patch(roi, detected_ubox)
                    else:
                        if raw_cnt == 0 and not img_err:
                            report.frames_empty += 1
                        consecutive_empty += 1
                        if active_text:
                            if active_empty_streak == 0:
                                active_first_empty_t = t_sec
                            active_empty_streak += 1
                            if active_empty_streak >= 2 or (t_sec - active_last_seen_t) > max_bridge_gap:
                                _flush_active(t_sec)

            prev_checked_t = t_sec

            # Adaptive sampling backoff bounded by active ocr_mode preset (scales cleanly when sample_fps <= 1.0)
            eff_trigger = min(int(preset["empty_trigger"]), 4) if base_interval >= 1.0 else int(preset["empty_trigger"])
            if not active_text and consecutive_empty >= eff_trigger:
                max_bo = min(3.0, max(float(preset["max_backoff_sec"]), base_interval * 2.0)) if base_interval >= 1.0 else float(preset["max_backoff_sec"])
                if consecutive_empty >= eff_trigger + 4:
                    current_interval_sec = max(base_interval, max_bo)
                else:
                    current_interval_sec = max(base_interval, min(max_bo, base_interval + 1.0))
                if current_interval_sec > base_interval:
                    report.adaptive_slowdown_skips += 1
            elif active_text:
                current_interval_sec = base_interval

            step_dyn = max(1, int(round(native_fps * current_interval_sec)))
            next_sample_local_idx = local_idx + step_dyn
            step_mid_idx = (local_idx + step_dyn // 2) if step_dyn >= 4 else -1
            backoff_mid_idx = (local_idx + step_dyn // 2) if (current_interval_sec > 0.55 and step_dyn >= 4) else -1

            now_wall = time.time()
            if partial_cues_cb and len(raw_spans) > last_partial_span_count and (now_wall - last_partial_emit_t >= 2.5):
                last_partial_emit_t = now_wall
                last_partial_span_count = len(raw_spans)
                try:
                    partial_built, _ = _build_cues_from_spans(raw_spans, track_rejects=False)
                    if partial_built:
                        partial_cues_cb(partial_built, last_t)
                except Exception:
                    pass

            if (progress_cb or stats_cb) and win_duration > 0 and (now_wall - last_progress_emit_t >= 0.8):
                last_progress_emit_t = now_wall
                elapsed_w = max(0.0, t_sec - win_start)
                pct = min(98.0, (elapsed_w / win_duration) * 100.0)
                elapsed_proc = round(now_wall - t0_wall, 1)
                speed_fps = round(report.frames_sampled / max(0.1, elapsed_proc), 2)
                rem_video = max(0.0, win_duration - elapsed_w)
                eta_s = round((rem_video / max(0.05, elapsed_w)) * elapsed_proc, 1) if elapsed_w > 0.2 else 0.0
                ram_now = get_safe_process_ram_mb()
                cpu_now = round(((time.process_time() - cpu_t0) / max(0.1, now_wall - t0_wall)) * 100.0, 1)
                msg = (
                    f"[{mode_key.upper()}] {report.frames_sampled} frame · {report.frames_with_text} có chữ "
                    f"· {speed_fps:.1f} f/s · còn ~{eta_s:.0f}s"
                )
                if progress_cb:
                    progress_cb(pct, msg)
                if stats_cb:
                    stats_cb(
                        {
                            "progress_percent": round(pct, 1),
                            "ocr_mode": mode_key,
                            "frames_checked": report.frames_sampled,
                            "frames_with_text": report.frames_with_text,
                            "frames_empty": report.frames_empty,
                            "segments_detected": len(raw_spans) + (1 if active_text else 0),
                            "processed_seconds": round(elapsed_w, 1),
                            "speed_fps": speed_fps,
                            "eta_seconds": eta_s,
                            "ram_mb": ram_now,
                            "cpu_percent": cpu_now,
                            "elapsed_seconds": elapsed_proc,
                            "current_interval_seconds": round(current_interval_sec, 1),
                            "message": msg,
                        }
                    )

            local_idx += 1

        final_t = min(win_end, last_t + base_interval) if win_end > 0 else (last_t + base_interval)
        if active_start is not None and active_text:
            raw_spans.append(
                (active_start, max(active_start + 0.4, min(final_t, active_last_seen_t + base_interval)), active_text, active_qbox, list(active_scores))
            )
        if was_cancelled and partial_cues_cb and raw_spans:
            try:
                partial_built, _ = _build_cues_from_spans(raw_spans, track_rejects=False)
                if partial_built:
                    partial_cues_cb(partial_built, last_t)
            except Exception:
                pass
    finally:
        cap.release()
        gc.collect()

    report.raw_spans_before_merge = len(raw_spans)
    cues, max_rel_end = _build_cues_from_spans(raw_spans, track_rejects=True)

    report.segments_after_grouping = len(cues)
    report.avg_confidence = (
        round(sum(c.confidence or 0.0 for c in cues) / len(cues), 3) if cues else 0.0
    )
    cov, missing_ivs, uncertain = compute_missing_intervals(
        cues,
        0.0 if return_relative_timestamps else win_start,
        max_rel_end if return_relative_timestamps else max(win_end, last_t),
    )
    report.coverage_ratio = cov
    report.missing_intervals = missing_ivs
    report.uncertain_gaps = uncertain
    report.sample_frames = debug_samples
    report.elapsed_seconds = round(time.time() - t0_wall, 2)
    report.ram_mb = get_safe_process_ram_mb()
    report.cpu_percent = round(((time.process_time() - cpu_t0) / max(0.05, report.elapsed_seconds)) * 100.0, 1)

    if len(cues) == 0:
        report.ocr_status = "failed"
        if report.frames_sampled == 0:
            report.first_failing_stage = "frame_sampling"
            report.failure_reason = "Không lấy mẫu được khung hình từ video."
        elif report.image_error_count > 0 and report.image_error_count >= report.frames_ocr_executed:
            report.first_failing_stage = "image_processing"
            report.failure_reason = f"Lỗi xử lý ảnh khi chạy OCR ({report.image_error_count} khung hình lỗi)."
        elif report.raw_detections == 0:
            report.first_failing_stage = "rapidocr_inference"
            report.failure_reason = "RapidOCR không nhận diện được chữ nào trong vùng ROI đã quét (kết quả rỗng)."
        elif report.valid_detections == 0:
            report.first_failing_stage = "filtering"
            report.failure_reason = f"Có {report.raw_detections} kết quả thô nhưng tất cả bị bộ lọc loại bỏ."
        else:
            report.first_failing_stage = "temporal_grouping"
            report.failure_reason = "Có nhận diện chữ hợp lệ nhưng bị loại ở bước gom câu/watermark."
    elif report.avg_confidence < 0.55 or (win_duration >= 20.0 and cov < 0.12):
        report.ocr_status = "low_confidence"
    else:
        report.ocr_status = "extracted"

    if stats_cb:
        stats_cb(
            {
                "progress_percent": 100.0,
                "ocr_mode": mode_key,
                "frames_checked": report.frames_sampled,
                "frames_with_text": report.frames_with_text,
                "frames_empty": report.frames_empty,
                "segments_detected": len(cues),
                "processed_seconds": round(win_duration, 1),
                "speed_fps": round(report.frames_sampled / max(0.1, report.elapsed_seconds), 2),
                "eta_seconds": 0.0,
                "ram_mb": report.ram_mb,
                "cpu_percent": report.cpu_percent,
                "elapsed_seconds": report.elapsed_seconds,
                "current_interval_seconds": report.sample_interval_seconds,
                "message": f"Hoàn tất OCR ({mode_key}): {len(cues)} câu phụ đề.",
            }
        )
    if progress_cb:
        progress_cb(100.0, f"Hoàn tất OCR: tạo được {len(cues)} câu phụ đề (tỷ lệ phủ {int(cov * 100)}%).")
    return cues, report


def extract_burned_in_subtitles_ocr(
    video_path: Path,
    sample_fps: Optional[float] = None,
    roi_bottom_ratio: float = 0.28,
    start_seconds: float = 0.0,
    end_seconds: Optional[float] = None,
    return_relative_timestamps: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    sample_interval_seconds: Optional[float] = None,
    stats_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ocr_mode: str = "balanced",
    roi_box: Optional[Dict[str, float]] = None,
    auto_detect_region: bool = True,
) -> List[SubtitleCue]:
    cues, _report = extract_burned_in_subtitles_ocr_with_report(
        video_path=video_path,
        sample_fps=sample_fps,
        roi_bottom_ratio=roi_bottom_ratio,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        return_relative_timestamps=return_relative_timestamps,
        progress_cb=progress_cb,
        cancel_check=cancel_check,
        sample_interval_seconds=sample_interval_seconds,
        stats_cb=stats_cb,
        ocr_mode=ocr_mode,
        roi_box=roi_box,
        auto_detect_region=auto_detect_region,
    )
    return cues
