"""100% local, offline Smart Voice Selection engine for audio-only speakers.

Strict product rules enforced here:
- ZERO Gemini / paid API calls.
- ZERO face / visual recognition.
- ZERO Bắc/Trung/Nam accent ranking score! (All 25 presets + clones stay eligible;
  default project voice is Northern standard Vietnamese 'Hải Đăng'.)
- NEVER infer real age from F0. `age_group` only matches when reliable voice metadata
  AND conservative transcript context both support it; otherwise 'unknown'.
- NEVER overwrite user-locked voices (`voice_locked=True`) or per-sentence `voice_override_id`.
- Uses outlier-filtered acoustic features across multiple clean utterances (pure numpy + soundfile/ffmpeg).
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_ffmpeg_path
from app.models import (
    DubbingProject,
    DubbingSegment,
    DubbingSpeaker,
    SpeakerSegment,
)
from app.providers.tts.voice_registry import list_all_voices

try:
    import soundfile as sf  # type: ignore
except Exception:
    sf = None  # pragma: no cover

DEFAULT_SYSTEM_VOICE = "Hải Đăng"
NARRATOR_VOICE_ID = "Thiện Minh"

# Conservative Vietnamese role/self-reference patterns.
# IMPORTANT: We distinguish speaker self-reference vs addressee!
_SELF_PRONOUNS_FEMALE = {"chị", "cô", "dì", "thím", "mợ", "mẹ", "má", "bà", "nàng", "thiếp", "muội", "tỷ"}
_SELF_PRONOUNS_MALE = {"anh", "chú", "cậu", "bố", "cha", "ba", "ông", "chàng", "lão", "huynh", "đệ", "trẫm", "bổn vương"}
_SELF_ELDERLY = {"lão", "già này", "cụ đây", "ông già", "bà già", "lão phu", "lão thân"}
_SELF_CHILD = {"bé ", "cháu ", "con đây", "con còn nhỏ"}

_ADDRESSEE_PREFIX_RE = re.compile(
    r"^\s*(ông|bà|cụ|lão|bố|mẹ|cha|má|anh|chị|em|cháu|con|thầy|cô|sếp|ngài|bác|chú|dì|cậu|bạn)\b",
    re.IGNORECASE,
)
_SELF_SUBJECT_RE = re.compile(
    r"\b(tôi|mình|tớ|em|anh|chị|cháu|con|cô|chú|bác|ông|bà|lão|ta|thiếp|trẫm|bổn\s+\w+|đệ|huynh|muội|tỷ)\s+"
    r"(?:sẽ|đã|đang|không|chẳng|chỉ|muốn|nghĩ|biết|thấy|làm|nói|đi|về|cũng|vẫn|còn|chưa|phải|tự|đến|xin|cảm|hứa|quên|nhớ|sợ|yêu|ghét)\b",
    re.IGNORECASE,
)

_NARRATION_CUES = (
    "năm đó", "ngày xưa", "sau này", "từ đó", "cuối cùng", "bấy giờ",
    "mỗi khi", "câu chuyện", "trong khi đó", "bất ngờ", "người ta", "truyền thuyết",
    "một hôm", "cuộc đời", "lúc ấy", "bước vào", "những năm",
)
_GENTLE_CUES = (
    "nhẹ nhàng", "dịu", "yêu thương", "nhớ em", "xin lỗi", "đừng buồn",
    "không sao đâu", "ngủ ngon", "bình tĩnh", "thật tốt", "cảm ơn",
)
_AUTHORITATIVE_CUES = (
    "im ngay", "nghe rõ", "ra lệnh", "cấm", "lập tức", "quỳ xuống",
    "ngươi", "kẻ nào", "chớ có", "bắt lấy", "đưa ra", "phán quyết", "kỷ luật",
)
_HUMOROUS_CUES = (
    "haha", "hihi", "trời ơi", "buồn cười", "đùa thôi", "lém", "tếu", "oái",
)


def _decode_window_mono_16k(audio_path: Path, start_s: float, end_s: float) -> Optional[np.ndarray]:
    dur = max(0.05, float(end_s) - float(start_s))
    if sf is not None and audio_path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        try:
            info = sf.info(str(audio_path))
            sr = int(info.samplerate)
            start_frame = max(0, int(start_s * sr))
            frames = max(1, int(dur * sr))
            data, _ = sf.read(str(audio_path), start=start_frame, frames=frames, dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            if sr != 16000 and len(mono) > 16:
                new_len = max(1, int(round(len(mono) * 16000.0 / sr)))
                mono = np.interp(
                    np.linspace(0, len(mono) - 1, new_len, dtype=np.float32),
                    np.arange(len(mono), dtype=np.float32),
                    mono,
                )
            return mono.astype(np.float32)
        except Exception:
            pass

    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        return None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        try:
            cmd = [
                ffmpeg, "-y", "-ss", f"{max(0.0, start_s):.3f}", "-t", f"{dur:.3f}",
                "-i", str(audio_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(tmp_wav),
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=15, shell=False)
            if proc.returncode == 0 and tmp_wav.is_file() and sf is not None:
                data, _ = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
                return data.mean(axis=1).astype(np.float32)
        finally:
            tmp_wav.unlink(missing_ok=True)
    except Exception:
        return None
    return None


def _estimate_frame_f0_autocorr(frame: np.ndarray, sr: int = 16000) -> Optional[float]:
    if len(frame) < 400:
        return None
    x = frame - np.mean(frame)
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 0.015:
        return None
    # Autocorrelation via FFT
    n = 1 << int(np.ceil(np.log2(len(x) * 2)))
    spec = np.fft.rfft(x, n=n)
    ac = np.fft.irfft(spec * np.conj(spec), n=n)[: len(x)]
    if ac[0] <= 1e-9:
        return None
    ac = ac / ac[0]
    min_lag = int(sr / 360.0)  # <= 360 Hz
    max_lag = min(len(ac) - 1, int(sr / 65.0))  # >= 65 Hz
    if max_lag <= min_lag + 2:
        return None
    region = ac[min_lag:max_lag]
    max_pk = float(np.max(region))
    if max_pk < 0.42:
        return None
    # Octave-safe peak selection: prefer longest lag (lowest F0) local peak >= 0.85 * max_pk
    # to avoid locking onto the 2nd harmonic (2x F0) on loud/emphatic male speech.
    thr = max(0.42, 0.85 * max_pk)
    chosen_idx = int(np.argmax(region))
    for k in range(len(region) - 2, 0, -1):
        if region[k] >= thr and region[k] >= region[k - 1] and region[k] >= region[k + 1]:
            chosen_idx = k
            break
    lag = min_lag + chosen_idx
    return float(sr / lag)


def _extract_utterance_features(wave: np.ndarray, sr: int = 16000) -> Optional[Dict[str, float]]:
    if wave is None or len(wave) < int(0.45 * sr):
        return None
    rms_all = float(np.sqrt(np.mean(wave * wave)))
    if rms_all < 0.012:
        return None

    frame_len = int(0.032 * sr)  # 512 samples
    hop = int(0.016 * sr)        # 256 samples
    f0_vals: List[float] = []
    centroids: List[float] = []
    rolloffs: List[float] = []
    low_ratios: List[float] = []
    frame_rms: List[float] = []
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
    low_mask = freqs < 450.0
    win = np.hanning(frame_len).astype(np.float32)

    for start in range(0, len(wave) - frame_len + 1, hop):
        fr = wave[start : start + frame_len]
        r = float(np.sqrt(np.mean(fr * fr)))
        frame_rms.append(r)
        if r < 0.015:
            continue
        f0 = _estimate_frame_f0_autocorr(fr, sr=sr)
        if f0 is not None and 65.0 <= f0 <= 360.0:
            f0_vals.append(f0)
        mag = np.abs(np.fft.rfft(fr * win))
        mag_sum = float(np.sum(mag))
        if mag_sum > 1e-6:
            c = float(np.sum(freqs * mag) / mag_sum)
            centroids.append(c)
            cumsum = np.cumsum(mag)
            idx85 = int(np.searchsorted(cumsum, 0.85 * mag_sum))
            idx85 = min(idx85, len(freqs) - 1)
            rolloffs.append(float(freqs[idx85]))
            e_pow = mag * mag
            e_tot = float(np.sum(e_pow))
            if e_tot > 1e-9:
                low_ratios.append(float(np.sum(e_pow[low_mask]) / e_tot))

    if not frame_rms:
        return None
    out: Dict[str, float] = {
        "rms_mean": rms_all,
        "rms_std": float(np.std(frame_rms)),
        "centroid_hz": float(np.median(centroids)) if centroids else 0.0,
        "rolloff_hz": float(np.median(rolloffs)) if rolloffs else 0.0,
        "low_band_ratio": float(np.median(low_ratios)) if low_ratios else 0.0,
        "f0_count": float(len(f0_vals)),
    }
    if len(f0_vals) >= 4:
        arr = np.array(f0_vals, dtype=np.float32)
        out["f0_median"] = float(np.median(arr))
        out["f0_q25"] = float(np.percentile(arr, 25))
        out["f0_q75"] = float(np.percentile(arr, 75))
        out["f0_p10"] = float(np.percentile(arr, 10))
        out["f0_p90"] = float(np.percentile(arr, 90))
    return out


def _iqr_filter(values: List[float]) -> List[float]:
    if len(values) < 4:
        return values
    arr = np.array(values, dtype=np.float32)
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = max(1.0, q3 - q1)
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    kept = [float(v) for v in arr if lo <= v <= hi]
    return kept or values


def build_speaker_acoustic_profile(
    audio_path: Optional[Path],
    turns: List[SpeakerSegment],
    speaker_lines: List[Tuple[str, float]],
    *,
    fallback_f0_hz: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute outlier-filtered acoustic profile from multiple clean, non-overlap utterances."""
    clean_turns = [
        t for t in turns
        if not t.is_overlap
        and float(t.duration_seconds or 0.0) >= 0.8
        and float(t.confidence or 0.0) >= 0.35
    ]
    # Prefer anchor turns, medium duration (1.0–6.0s), highest confidence
    clean_turns.sort(
        key=lambda t: (
            1 if t.is_anchor else 0,
            1 if 1.0 <= float(t.duration_seconds or 0.0) <= 6.5 else 0,
            float(t.confidence or 0.0),
            float(t.duration_seconds or 0.0),
        ),
        reverse=True,
    )
    selected = clean_turns[:12]

    f0_medians: List[float] = []
    f0_rms_pairs: List[Tuple[float, float, float]] = []  # (f0_med, rms_mean, low_band_ratio)
    f0_lows: List[float] = []
    f0_highs: List[float] = []
    centroids: List[float] = []
    rolloffs: List[float] = []
    low_ratios: List[float] = []
    rms_list: List[float] = []
    rms_stds: List[float] = []
    total_used_sec = 0.0
    used_turns = 0

    if audio_path is not None and audio_path.is_file() and selected:
        for t in selected:
            # Cap clip analysis window to 6s so one long turn doesn't skew runtime
            s_t = float(t.start_time)
            e_t = min(float(t.end_time), s_t + 6.0)
            wave = _decode_window_mono_16k(audio_path, s_t, e_t)
            feat = _extract_utterance_features(wave) if wave is not None else None
            if feat is None:
                continue
            used_turns += 1
            total_used_sec += (e_t - s_t)
            rms_list.append(feat["rms_mean"])
            rms_stds.append(feat["rms_std"])
            if feat["centroid_hz"] > 0:
                centroids.append(feat["centroid_hz"])
            if feat["rolloff_hz"] > 0:
                rolloffs.append(feat["rolloff_hz"])
            if feat.get("low_band_ratio", 0.0) > 0:
                low_ratios.append(feat["low_band_ratio"])
            if "f0_median" in feat:
                f0_medians.append(feat["f0_median"])
                f0_rms_pairs.append((feat["f0_median"], feat["rms_mean"], feat.get("low_band_ratio", 0.0)))
                f0_lows.append(feat["f0_p10"])
                f0_highs.append(feat["f0_p90"])

    # Compute speaking rate (chars/sec) across speaker's translated lines
    cps_samples: List[float] = []
    for txt, dur_s in speaker_lines:
        clean_len = len((txt or "").strip())
        if clean_len >= 4 and 0.4 <= dur_s <= 15.0:
            cps_samples.append(clean_len / dur_s)
    speech_rate_cps = round(float(np.median(cps_samples)), 2) if cps_samples else None

    # Prefer calmer non-shouting utterances when estimating fundamental pitch for gender cues
    if len(f0_rms_pairs) >= 3:
        med_rms_p = float(np.median([r for _, r, _ in f0_rms_pairs]))
        calm_f0s = [f for f, r, _ in f0_rms_pairs if r <= max(0.055, med_rms_p * 1.45)]
        if len(calm_f0s) >= 2:
            f0_medians = calm_f0s

    f0_clean = _iqr_filter(f0_medians)
    cent_clean = _iqr_filter(centroids)
    roll_clean = _iqr_filter(rolloffs)
    rms_clean = _iqr_filter(rms_list)
    low_clean = _iqr_filter(low_ratios)

    f0_med: Optional[float] = round(float(np.median(f0_clean)), 1) if f0_clean else (round(float(fallback_f0_hz), 1) if fallback_f0_hz else None)
    if len(f0_clean) >= 2:
        f0_iqr = round(float(np.percentile(f0_clean, 75) - np.percentile(f0_clean, 25)), 1)
    else:
        f0_iqr = 0.0
    if f0_lows and f0_highs:
        f0_range = round(max(0.0, float(np.median(f0_highs) - np.median(f0_lows))), 1)
    else:
        f0_range = 0.0

    cent_hz = round(float(np.median(cent_clean)), 1) if cent_clean else None
    roll_hz = round(float(np.median(roll_clean)), 1) if roll_clean else None
    low_band_ratio = round(float(np.median(low_clean)), 3) if low_clean else None
    rms_mean = round(float(np.median(rms_clean)), 4) if rms_clean else None
    rms_std = round(float(np.median(rms_stds)), 4) if rms_stds else None

    # Detect screaming / distant harmonic-dominated speech where F0 jumps up by an octave
    is_shout_dominated = bool(
        rms_mean is not None
        and low_band_ratio is not None
        and rms_mean >= 0.12
        and low_band_ratio < 0.08
        and (f0_med is not None and f0_med >= 185.0)
    )

    # Pitch band & soft vocal gender cue (NEVER age!)
    pitch_band = "unknown"
    gender_cue = "unknown"
    gender_cue_conf = 0.0
    if is_shout_dominated:
        pitch_band = "high"
        # Do not confidently label loud harmonic-only shouts as female (shouting males frequently jump > 220 Hz)
        gender_cue = "unknown"
        gender_cue_conf = 0.18
    elif f0_med is not None:
        if f0_med < 145.0:
            pitch_band = "low"
            gender_cue = "male"
            gender_cue_conf = 0.78 if f0_med < 128.0 else 0.66
        elif f0_med < 162.0:
            pitch_band = "medium"
            # Emotional/loud male speech frequently sits at 145–162 Hz; keep as soft male hint
            gender_cue = "male"
            gender_cue_conf = 0.56 if (cent_hz is None or cent_hz < 1750.0) else 0.44
        elif f0_med <= 185.0:
            pitch_band = "medium"
            # Overlap zone (e.g. male singing vs low female speech): break ties softly using spectral centroid
            if cent_hz is not None and cent_hz < 1550.0:
                gender_cue = "male"
                gender_cue_conf = 0.52
            elif cent_hz is not None and cent_hz > 1950.0:
                gender_cue = "female"
                gender_cue_conf = 0.52
            else:
                gender_cue = "unknown"
                gender_cue_conf = 0.25
        else:
            pitch_band = "high"
            gender_cue = "female"
            gender_cue_conf = 0.78 if f0_med > 205.0 else 0.62
            if low_band_ratio is not None and low_band_ratio < 0.06:
                gender_cue_conf = round(gender_cue_conf * 0.65, 2)

    # Tone hints derived purely from acoustic spectrum
    tone_hints: List[str] = []
    if pitch_band in {"low", "medium", "high"}:
        tone_hints.append(pitch_band)
    if cent_hz is not None:
        if cent_hz >= 2100.0:
            tone_hints.append("bright")
        elif cent_hz <= 1450.0:
            tone_hints.append("warm")

    # Reduce confidence when data is sparse
    sample_factor = min(1.0, (used_turns / 4.0) * 0.65 + (total_used_sec / 10.0) * 0.35) if used_turns > 0 else (0.35 if f0_med else 0.0)
    acoustic_confidence = round(sample_factor, 2)
    if gender_cue != "unknown":
        gender_cue_conf = round(min(0.88, gender_cue_conf * (0.55 + 0.45 * sample_factor)), 2)

    return {
        "f0_median_hz": f0_med,
        "f0_iqr_hz": f0_iqr,
        "f0_range_hz": f0_range,
        "spectral_centroid_hz": cent_hz,
        "spectral_rolloff_hz": roll_hz,
        "low_band_ratio": low_band_ratio,
        "shout_dominated": is_shout_dominated,
        "rms_mean": rms_mean,
        "rms_std": rms_std,
        "speech_rate_cps": speech_rate_cps,
        "pitch_band": pitch_band,
        "tone_hints": tone_hints,
        "gender_cue": gender_cue,
        "gender_cue_confidence": gender_cue_conf,
        "turns_used": used_turns,
        "seconds_used": round(total_used_sec, 2),
        "acoustic_confidence": acoustic_confidence,
        # Explicit safeguard: age is NEVER derived from F0
        "age_from_f0": False,
    }


def analyze_transcript_hints(lines: List[str]) -> Dict[str, Any]:
    """Conservative rule-based Vietnamese transcript analysis.

    Distinguishes speaker self-references from addressees at the start of clauses.
    Never concludes age/gender from a single ambiguous pronoun.
    """
    sample = [ln.strip() for ln in lines if ln and ln.strip()][:10]
    if not sample:
        return {
            "lines_analyzed": 0,
            "gender_hint": "unknown",
            "gender_confidence": 0.0,
            "age_hint": "unknown",
            "age_confidence": 0.0,
            "style_hints": [],
            "signals": [],
        }

    male_hits = 0
    female_hits = 0
    elderly_hits = 0
    child_hits = 0
    style_scores: Dict[str, int] = {"narration": 0, "gentle": 0, "authoritative": 0, "humorous": 0}
    signals: List[str] = []

    for line in sample:
        low = line.lower()
        # Extract speaker self-subject pronouns.
        # Only skip a clause-initial token as addressee when followed by comma/"ơi"/vocative OR
        # when a different self-reference pronoun appears later (e.g. "Ông quên mất cháu...").
        m_addr = _ADDRESSEE_PREFIX_RE.match(low)
        addressee_tok = m_addr.group(1).lower() if m_addr else None
        vocative_punct = bool(re.match(r"^\s*\w+\s*(?:,|ơi\b|à\b|ạ\b)", low))
        other_pronouns = {
            t for t in re.findall(
                r"\b(cháu|con|em|tôi|mình|tớ|đệ|muội)\b", low
            )
            if t != addressee_tok
        }
        skip_leading = bool(addressee_tok and (vocative_punct or other_pronouns))

        for m in _SELF_SUBJECT_RE.finditer(low):
            tok = m.group(1).strip().lower()
            if skip_leading and tok == addressee_tok and m.start() == 0:
                continue
            if tok in _SELF_PRONOUNS_MALE:
                male_hits += 1
            elif tok in _SELF_PRONOUNS_FEMALE:
                female_hits += 1

        if any(cue in low for cue in _SELF_ELDERLY):
            elderly_hits += 1
        if any(cue in low for cue in _SELF_CHILD):
            child_hits += 1

        if any(cue in low for cue in _NARRATION_CUES):
            style_scores["narration"] += 1
        if any(cue in low for cue in _GENTLE_CUES):
            style_scores["gentle"] += 1
        if any(cue in low for cue in _AUTHORITATIVE_CUES):
            style_scores["authoritative"] += 1
        if any(cue in low for cue in _HUMOROUS_CUES):
            style_scores["humorous"] += 1

    gender_hint = "unknown"
    gender_conf = 0.0
    if male_hits >= 2 and female_hits == 0:
        gender_hint = "male"
        gender_conf = min(0.75, 0.45 + 0.1 * male_hits)
        signals.append(f"Ngữ cảnh tự xưng nghiêng về nam ({male_hits} câu)")
    elif female_hits >= 2 and male_hits == 0:
        gender_hint = "female"
        gender_conf = min(0.75, 0.45 + 0.1 * female_hits)
        signals.append(f"Ngữ cảnh tự xưng nghiêng về nữ ({female_hits} câu)")

    # Age hint strictly requires >= 2 consistent self-reference cues
    age_hint = "unknown"
    age_conf = 0.0
    if elderly_hits >= 2 and child_hits == 0:
        age_hint = "elderly"
        age_conf = 0.65
        signals.append(f"Ngữ cảnh tự xưng có dấu hiệu lớn tuổi ({elderly_hits} câu)")
    elif child_hits >= 2 and elderly_hits == 0:
        age_hint = "child"
        age_conf = 0.60
        signals.append(f"Ngữ cảnh tự xưng có dấu hiệu nhỏ tuổi ({child_hits} câu)")

    style_hints = [k for k, v in sorted(style_scores.items(), key=lambda x: -x[1]) if v >= 1][:2]
    if style_hints:
        signals.append("Phong cách thoại: " + ", ".join(style_hints))

    return {
        "lines_analyzed": len(sample),
        "gender_hint": gender_hint,
        "gender_confidence": round(gender_conf, 2),
        "age_hint": age_hint,
        "age_confidence": round(age_conf, 2),
        "style_hints": style_hints,
        "signals": signals,
    }


def _voice_matches_style(voice: Dict[str, Any], style_hints: List[str]) -> float:
    if not style_hints:
        return 0.0
    v_styles = {str(s).lower() for s in (voice.get("style") or [])}
    desc = str(voice.get("description") or "").lower()
    if any(sh in v_styles for sh in style_hints):
        return 1.0
    if "narration" in style_hints and ("kể" in desc or "truyện" in desc or "narration" in v_styles or "storytelling" in v_styles):
        return 0.9
    if "gentle" in style_hints and ("nhẹ" in desc or "ấm" in desc or "tự nhiên" in desc):
        return 0.7
    if "authoritative" in style_hints and ("tin tức" in desc or "trầm" in desc or "quyền" in desc):
        return 0.65
    return 0.0


def _score_voice_for_speaker(
    voice: Dict[str, Any],
    profile: Dict[str, Any],
    tx_hints: Dict[str, Any],
    *,
    is_primary: bool,
    primary_used_voices: set[str],
    all_used_voices: set[str],
    default_voice_id: str,
) -> Tuple[float, List[str]]:
    """Score one candidate voice against speaker profile & transcript hints.

    CRITICAL: NO accent (Bắc/Trung/Nam) term exists in this scoring function!
    """
    reasons: List[str] = []
    score = 0.0
    vid = str(voice.get("voice_id") or "")
    v_gender = str(voice.get("gender") or "unknown").lower()
    v_age = str(voice.get("age_group") or "unknown").lower()
    v_tones = {str(t).lower() for t in (voice.get("voice_tone") or [])}

    # Combine soft acoustic gender cue + conservative transcript hint
    ac_g = profile.get("gender_cue", "unknown")
    ac_gc = float(profile.get("gender_cue_confidence", 0.0))
    tx_g = tx_hints.get("gender_hint", "unknown")
    tx_gc = float(tx_hints.get("gender_confidence", 0.0))

    target_gender = "unknown"
    gender_weight = 0.0
    if ac_g != "unknown" and tx_g != "unknown":
        if ac_g == tx_g:
            target_gender = ac_g
            gender_weight = min(0.95, 0.55 * ac_gc + 0.45 * tx_gc + 0.12)
        else:
            # Contradiction between F0 cue and transcript -> stay honest & cautious
            target_gender = "unknown"
            gender_weight = 0.0
    elif ac_g != "unknown":
        target_gender = ac_g
        gender_weight = ac_gc * 0.85
    elif tx_g != "unknown":
        target_gender = tx_g
        gender_weight = tx_gc * 0.75

    # 1. Soft gender match (max 0.42)
    if target_gender in {"male", "female"} and v_gender in {"male", "female"}:
        if v_gender == target_gender:
            score += 0.42 * gender_weight
            label = "nam" if target_gender == "male" else "nữ"
            reasons.append(f"Chất giọng phù hợp với đặc trưng {label} (gợi ý mềm)")
        else:
            score -= 0.18 * gender_weight
    elif v_gender == "neutral":
        score += 0.10

    # 2. Acoustic pitch/tone alignment (max 0.25)
    p_band = profile.get("pitch_band", "unknown")
    tone_hints = set(profile.get("tone_hints") or [])
    if p_band != "unknown" and v_tones:
        if p_band in v_tones:
            score += 0.16
            reasons.append(f"Cao độ tương đồng ({p_band})")
        elif (tone_hints & v_tones):
            score += 0.10
            reasons.append("Âm sắc tương đồng")
    elif p_band == "unknown":
        score += 0.04

    # 3. Age group match — ONLY when BOTH voice metadata & transcript hint are reliable (max 0.16)
    tx_age = tx_hints.get("age_hint", "unknown")
    tx_ac = float(tx_hints.get("age_confidence", 0.0))
    if tx_age != "unknown" and v_age != "unknown":
        if tx_age == v_age:
            score += 0.16 * tx_ac
            reasons.append(f"Khớp nhóm tuổi có metadata xác nhận ({v_age})")
        else:
            score -= 0.08 * tx_ac

    # 4. Speaking style match (max 0.18)
    s_match = _voice_matches_style(voice, tx_hints.get("style_hints") or [])
    if s_match > 0:
        score += 0.18 * s_match
        reasons.append("Phong cách thể hiện phù hợp nội dung thoại")
    elif "natural" in {str(s).lower() for s in (voice.get("style") or [])}:
        score += 0.06

    # 5. Neutral tie-breaker for project default voice when evidence is weak (no accent ranking!)
    if vid == default_voice_id:
        score += 0.04

    # 6. Anti-duplicate penalty (strong for primary speakers, gentle for minor speakers)
    if is_primary and vid in primary_used_voices:
        score -= 0.26
    elif vid in all_used_voices:
        score -= 0.06

    # Base floor if voice is usable & available
    score = max(0.0, min(1.0, score + 0.18))
    if not reasons:
        reasons.append("Đề xuất từ kho giọng cục bộ (chưa đủ dữ liệu âm thanh để phân loại rõ)")
    return round(score, 4), reasons


def _resolve_confidence_and_status(
    best_score: float,
    profile: Dict[str, Any],
    tx_hints: Dict[str, Any],
) -> Tuple[float, str, bool]:
    ac_c = float(profile.get("acoustic_confidence", 0.0))
    has_g_cue = profile.get("gender_cue", "unknown") != "unknown" or tx_hints.get("gender_hint", "unknown") != "unknown"
    # Honest confidence: scale down when utterance evidence is thin
    conf = best_score * (0.58 + 0.42 * max(ac_c, float(tx_hints.get("gender_confidence", 0.0))))
    if not has_g_cue:
        conf = min(conf, 0.56)
    conf = round(max(0.0, min(0.95, conf)), 2)

    if conf >= 0.72:
        return conf, "recommended", False
    if conf >= 0.46:
        return conf, "suggested", True
    return conf, "needs_manual_selection", True


def recommend_voices_for_project(
    db: Session,
    project_id: str,
    *,
    apply_to_unlocked: bool = False,
) -> Dict[str, Any]:
    """Run local Smart Voice Selection across all active speakers in a project.

    - Loads ALL 25 VieNeu presets + Voice Clones + any future voices dynamically.
    - Respects `voice_locked=True` speakers (NEVER overwrites user's manual selection!).
    - Respects sentence-level `voice_override_id`.
    - Zero accent scoring, zero F0 age guessing, zero paid APIs.
    """
    from app.services.speaker_service import resolve_project_audio_source

    dp = db.scalar(select(DubbingProject).where(DubbingProject.project_id == project_id))
    if not dp:
        return {"ok": False, "recommendations": [], "reason": "Chưa có cấu hình lồng tiếng cho dự án."}

    voice_res = list_all_voices(db, project_id=project_id, include_presets=True, include_disabled=False)
    voices = [v for v in (voice_res.get("voices") or []) if not v.get("is_disabled")]
    if not voices:
        return {"ok": False, "recommendations": [], "reason": "Kho giọng hiện trống."}

    speakers = list(
        db.scalars(
            select(DubbingSpeaker)
            .where(DubbingSpeaker.dubbing_project_id == dp.id, DubbingSpeaker.status != "merged")
        ).all()
    )
    active_speakers = [s for s in speakers if s.is_auto_detected or s.turn_count > 0 or s.speaker_key != "default_speaker"]
    if not active_speakers:
        active_speakers = speakers

    # Order primary speakers first by total speech duration
    active_speakers.sort(key=lambda s: (-(s.total_speech_seconds or 0.0), -(s.turn_count or 0), s.speaker_key))
    total_speech_all = sum(max(0.0, s.total_speech_seconds or 0.0) for s in active_speakers) or 1.0

    all_turns = list(
        db.scalars(select(SpeakerSegment).where(SpeakerSegment.dubbing_project_id == dp.id)).all()
    )
    turns_by_uuid: Dict[str, List[SpeakerSegment]] = {}
    for t in all_turns:
        if t.speaker_uuid:
            turns_by_uuid.setdefault(t.speaker_uuid, []).append(t)

    all_segs = list(
        db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)).all()
    )
    segs_by_uuid: Dict[str, List[DubbingSegment]] = {}
    for g in all_segs:
        if g.speaker_uuid:
            segs_by_uuid.setdefault(g.speaker_uuid, []).append(g)

    audio_src = resolve_project_audio_source(db, project_id)
    default_voice_id = (dp.default_voice_id or "").strip() or DEFAULT_SYSTEM_VOICE

    # Seed anti-duplicate tracking with already user-locked voices + reserved NARRATOR_VOICE_ID.
    primary_used: set[str] = {NARRATOR_VOICE_ID} | {
        s.voice_id
        for s in active_speakers
        if (getattr(s, "voice_locked", False) or s.speaker_key == "SPEAKER_00") and s.voice_id
    }
    all_used: set[str] = set(primary_used)
    recommendations: List[Dict[str, Any]] = []
    # Never recommend the narrator-exclusive voice to any character speaker.
    voices = [v for v in voices if str(v.get("voice_id") or "") != NARRATOR_VOICE_ID] or voices

    for idx, sp in enumerate(active_speakers):
        if sp.speaker_key == "SPEAKER_00":
            # Protected narrator speaker keeps its locked voice ('Hải Đăng' or 'Trúc Ly').
            if sp.voice_id:
                all_used.add(sp.voice_id)
                primary_used.add(sp.voice_id)
            continue
        sp_turns = turns_by_uuid.get(sp.speaker_uuid, [])
        sp_segs = segs_by_uuid.get(sp.speaker_uuid, [])
        lines_with_dur = [
            (g.translated_text or "", max(0.1, ((g.end_ms or 0) - (g.start_ms or 0)) / 1000.0))
            for g in sp_segs
            if (g.translated_text or "").strip()
        ]
        profile = build_speaker_acoustic_profile(
            audio_src,
            sp_turns,
            lines_with_dur,
            fallback_f0_hz=sp.f0_median_hz,
        )
        # Single gender source: trust ECAPA-TDNN Q8 vocal_group persisted on the speaker
        # instead of letting raw F0 overwrite it.
        if sp.vocal_group in ("male_like", "female_like"):
            profile["vocal_group"] = sp.vocal_group
            if sp.vocal_group_confidence is not None:
                profile["vocal_group_confidence"] = float(sp.vocal_group_confidence)
            profile["gender_source"] = "ecapa_q8"
        tx_hints = analyze_transcript_hints([t for t, _ in lines_with_dur])
        is_primary = (idx < 3) or ((sp.total_speech_seconds or 0.0) / total_speech_all >= 0.15)

        scored: List[Tuple[float, List[str], Dict[str, Any]]] = []
        for v in voices:
            sc, rlist = _score_voice_for_speaker(
                v,
                profile,
                tx_hints,
                is_primary=is_primary,
                primary_used_voices=primary_used,
                all_used_voices=all_used,
                default_voice_id=default_voice_id,
            )
            scored.append((sc, rlist, v))
        scored.sort(key=lambda x: (-x[0], 0 if x[2].get("voice_id") == default_voice_id else 1, str(x[2].get("voice_id"))))

        # Strict distinct-voice guarantee: pick highest-scoring UNUSED voice whenever one exists.
        unused_scored = [item for item in scored if str(item[2]["voice_id"]) not in all_used]
        chosen_entry = unused_scored[0] if unused_scored else scored[0]
        best_score, best_reasons, best_voice = chosen_entry
        conf, rec_status, requires_confirm = _resolve_confidence_and_status(best_score, profile, tx_hints)
        if tx_hints.get("signals"):
            best_reasons = best_reasons + tx_hints["signals"][:2]

        rec_vid: Optional[str] = str(best_voice["voice_id"])
        alternatives = [
            {
                "voice_id": str(item[2]["voice_id"]),
                "display_name": str(item[2].get("display_name") or item[2]["voice_id"]),
                "score": round(item[0], 2),
                "gender": item[2].get("gender") or "unknown",
                "age_group": item[2].get("age_group") or "unknown",
            }
            for item in (unused_scored[1:4] if len(unused_scored) > 1 else scored[1:4])
        ]

        all_used.add(rec_vid)
        primary_used.add(rec_vid)

        # Persist recommendation metadata on speaker row
        sp.acoustic_profile_json = json.dumps(profile, ensure_ascii=False)
        sp.recommended_voice_id = rec_vid
        sp.recommendation_confidence = conf
        sp.recommendation_reason_json = json.dumps(best_reasons, ensure_ascii=False)
        sp.recommendation_alternatives_json = json.dumps(alternatives, ensure_ascii=False)
        if profile.get("f0_median_hz") is not None:
            sp.f0_median_hz = float(profile["f0_median_hz"])
        if profile.get("pitch_band"):
            sp.pitch_band = str(profile["pitch_band"])

        locked = bool(getattr(sp, "voice_locked", False))
        applied_now = False
        cur_gender = None
        if sp.voice_id:
            for _v in voices:
                if str(_v.get("voice_id")) == sp.voice_id:
                    cur_gender = str(_v.get("gender") or "").lower()
                    break
        target_vg = profile.get("vocal_group")
        gender_mismatch = (
            (target_vg == "male_like" and cur_gender == "female")
            or (target_vg == "female_like" and cur_gender == "male")
        )
        if apply_to_unlocked and not locked and rec_vid and (not sp.voice_id or gender_mismatch):
            sp.voice_id = rec_vid
            applied_now = True
        elif apply_to_unlocked and not locked and rec_vid:
            # Keep existing compatible voice to avoid needless churn
            sp.voice_id = rec_vid if sp.voice_id == rec_vid else sp.voice_id

        recommendations.append(
            {
                "speaker_uuid": sp.speaker_uuid,
                "speaker_key": sp.speaker_key,
                "display_name": sp.display_name,
                "is_primary": is_primary,
                "voice_locked": locked,
                "current_voice_id": sp.voice_id,
                "recommended_voice_id": rec_vid,
                "confidence": conf,
                "status": rec_status,
                "reason": best_reasons,
                "alternatives": alternatives,
                "requires_confirmation": requires_confirm,
                "applied": applied_now,
                "acoustic_profile": profile,
                "transcript_hints": tx_hints,
                "accent_scoring_used": False,
                "age_inferred_from_f0": False,
            }
        )

    db.flush()
    return {
        "ok": True,
        "engine": "local_acoustic_rule_v04",
        "accent_scoring_used": False,
        "age_inferred_from_f0": False,
        "voices_considered": len(voices),
        "default_voice_id": default_voice_id,
        "recommendations": recommendations,
    }
