"""Expressive acoustic & optional Gemini prosody analysis for natural single-narrator dubbing."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import get_ffmpeg_path
from app.pipeline.text_filters import CREDIT_SKIP_REASON, is_credit_or_metadata_line

logger = logging.getLogger(__name__)

EMOTION_PRESETS: Dict[str, Dict[str, Any]] = {
    "neutral": {
        "label_vi": "Tự nhiên",
        "temperature": 0.78,
        "top_k": 25,
        "top_p": 0.94,
        "pitch_bias": 0.0,
        "rate_bias": 1.0,
        "energy_bias": 1.0,
        "emotion_db": 0.0,
        "style": "neutral",
    },
    "cheerful": {
        "label_vi": "Hào hứng / Vui",
        "temperature": 0.88,
        "top_k": 32,
        "top_p": 0.96,
        "pitch_bias": 0.65,
        "rate_bias": 1.02,
        "energy_bias": 1.12,
        "emotion_db": 1.2,
        "style": "neutral",
    },
    "surprised": {
        "label_vi": "Ngạc nhiên",
        "temperature": 0.92,
        "top_k": 34,
        "top_p": 0.96,
        "pitch_bias": 0.85,
        "rate_bias": 1.03,
        "energy_bias": 1.20,
        "emotion_db": 1.8,
        "style": "neutral",
    },
    "tense": {
        "label_vi": "Gấp gáp / Căng thẳng",
        "temperature": 0.88,
        "top_k": 30,
        "top_p": 0.95,
        "pitch_bias": 0.40,
        "rate_bias": 1.04,
        "energy_bias": 1.16,
        "emotion_db": 1.5,
        "style": "neutral",
    },
    "angry": {
        "label_vi": "Mạnh mẽ / Giận dữ",
        "temperature": 0.92,
        "top_k": 34,
        "top_p": 0.96,
        "pitch_bias": 0.55,
        "rate_bias": 1.03,
        "energy_bias": 1.30,
        "emotion_db": 2.5,
        "style": "neutral",
    },
    "sad": {
        "label_vi": "Trầm buồn",
        "temperature": 0.64,
        "top_k": 20,
        "top_p": 0.90,
        "pitch_bias": -0.75,
        "rate_bias": 0.94,
        "energy_bias": 0.86,
        "emotion_db": -1.5,
        "style": "neutral",
    },
    "whisper": {
        "label_vi": "Thì thầm / Nhẹ nhàng",
        "temperature": 0.60,
        "top_k": 18,
        "top_p": 0.89,
        "pitch_bias": -0.40,
        "rate_bias": 0.94,
        "energy_bias": 0.68,
        "emotion_db": -3.5,
        "style": "neutral",
    },
    "calm": {
        "label_vi": "Êm dịu / Kể chuyện",
        "temperature": 0.68,
        "top_k": 22,
        "top_p": 0.91,
        "pitch_bias": -0.25,
        "rate_bias": 0.96,
        "energy_bias": 0.90,
        "emotion_db": -1.0,
        "style": "neutral",
    },
}

_PAUSE_CUE_RE = re.compile(r"\s+(nhưng|nhưng mà|vì vậy|cho nên|tuy nhiên|thực ra|bởi vì)\s+", re.IGNORECASE)
_INLINE_TAG_RE = re.compile(r"\[(cười|chuckle|thở dài|sigh|hắng giọng|clear[_ ]throat)\]", re.IGNORECASE)
_PAREN_NOTE_RE = re.compile(r"\s*\([^)]{1,80}\)")
_BRACKET_NOTE_RE = re.compile(r"\s*\[(?!cười|chuckle|thở dài|sigh|hắng giọng|clear[_ ]throat)[^\]]{1,80}\]")


def clean_text_for_tts(text: str) -> str:
    """Strip parenthetical/editorial annotations and clean punctuation for natural TTS reading.

    Never mutates the approved subtitle text stored in DB.
    """
    t = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not t:
        return ""
    # Replace line breaks between complete sentences cleanly without inserting stray commas
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    joined_parts: List[str] = []
    for idx, ln in enumerate(lines):
        if idx > 0 and joined_parts:
            prev = joined_parts[-1]
            if prev[-1] not in ".!?,;:…":
                joined_parts.append(prev + ". " + ln)
                joined_parts.pop(-2)
                continue
        joined_parts.append(ln)
    t = " ".join(joined_parts)
    # Remove parenthetical stage/translator notes while keeping whitelisted VieNeu cues
    stripped = _PAREN_NOTE_RE.sub(" ", t)
    stripped = _BRACKET_NOTE_RE.sub(" ", stripped)
    t = stripped.strip() if stripped.strip() else re.sub(r"[()]", " ", t)
    # Collapse awkward repeated punctuation or trailing commas
    t = re.sub(r"\.{4,}", "...", t)
    t = re.sub(r"!{2,}", "!", t)
    t = re.sub(r"\?{2,}", "?", t)
    t = re.sub(r",\s*,+", ", ", t)
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"[,;:]+\s*$", "", t).strip()
    return t


def get_emotion_db_offset(prosody: Optional[Dict[str, Any]]) -> float:
    """Return calibrated dB offset for an emotion preset (clamped safely to [-4.0, +3.0] dB)."""
    if not prosody:
        return 0.0
    if prosody.get("emotion_db") is not None:
        try:
            return round(max(-4.0, min(3.0, float(prosody["emotion_db"]))), 2)
        except Exception:
            pass
    emo = str(prosody.get("emotion") or "neutral").strip().lower()
    return float(EMOTION_PRESETS.get(emo, EMOTION_PRESETS["neutral"]).get("emotion_db", 0.0))


def neutral_prosody_dict(translated_text: str) -> Dict[str, Any]:
    return {
        "emotion": "neutral",
        "emotion_vi": EMOTION_PRESETS["neutral"]["label_vi"],
        "spoken_text": (translated_text or "").strip(),
        "temperature": 0.78,
        "top_k": 25,
        "top_p": 0.94,
        "pitch_semitones": 0.0,
        "delivery_rate": 1.0,
        "energy_gain": 1.0,
        "style": "neutral",
        "source": "neutral",
        "custom_spoken": False,
    }


def parse_segment_prosody(raw_json: Optional[str], fallback_text: str = "") -> Dict[str, Any]:
    base = neutral_prosody_dict(fallback_text)
    if not raw_json:
        return base
    try:
        parsed = json.loads(raw_json)
        if isinstance(parsed, dict):
            emo = str(parsed.get("emotion") or "neutral").strip().lower()
            if emo not in EMOTION_PRESETS:
                emo = "neutral"
            base["emotion"] = emo
            base["emotion_vi"] = str(parsed.get("emotion_vi") or EMOTION_PRESETS[emo]["label_vi"])
            spoken = str(parsed.get("spoken_text") or fallback_text or "").strip()
            base["spoken_text"] = spoken or (fallback_text or "").strip()
            base["temperature"] = round(max(0.50, min(0.98, float(parsed.get("temperature", EMOTION_PRESETS[emo]["temperature"])))), 3)
            base["top_k"] = max(14, min(48, int(parsed.get("top_k", EMOTION_PRESETS[emo]["top_k"]))))
            base["top_p"] = round(max(0.84, min(0.98, float(parsed.get("top_p", EMOTION_PRESETS[emo]["top_p"])))), 3)
            base["pitch_semitones"] = round(max(-1.3, min(1.3, float(parsed.get("pitch_semitones", 0.0)))), 3)
            base["delivery_rate"] = round(max(0.92, min(1.06, float(parsed.get("delivery_rate", 1.0)))), 3)
            base["energy_gain"] = round(max(0.65, min(1.38, float(parsed.get("energy_gain", 1.0)))), 3)
            base["emotion_db"] = round(
                max(-4.0, min(3.0, float(parsed.get("emotion_db", EMOTION_PRESETS[emo].get("emotion_db", 0.0))))),
                2,
            )
            base["style"] = str(parsed.get("style") or EMOTION_PRESETS[emo]["style"])
            base["source"] = str(parsed.get("source") or "acoustic")
            base["custom_spoken"] = bool(parsed.get("custom_spoken", False))
    except Exception:
        pass
    return base


def prosody_cache_signature(prosody: Optional[Dict[str, Any]], *, expressive_enabled: bool) -> str:
    if not expressive_enabled or not prosody:
        return "flat_neutral_v1"
    key_obj = {
        "emo": prosody.get("emotion", "neutral"),
        "spoken": prosody.get("spoken_text", ""),
        "t": round(float(prosody.get("temperature", 0.78)), 2),
        "k": int(prosody.get("top_k", 25)),
        "p": round(float(prosody.get("top_p", 0.94)), 2),
        "style": prosody.get("style", "neutral"),
    }
    return hashlib.sha256(json.dumps(key_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def format_spoken_phrasing(translated_text: str, emotion: str = "neutral") -> str:
    """
    Add natural breath pauses for TTS cadence without altering subtitle words or stored subtitle text.
    """
    text = clean_text_for_tts(translated_text)
    if not text:
        return ""
    if any(ch in text for ch in (",", ";", "—", "...")):
        spoken = text
    elif len(text.split()) >= 10:
        spoken = _PAUSE_CUE_RE.sub(r", \1 ", text, count=1)
    else:
        spoken = text

    if emotion in {"sad", "whisper"} and spoken.endswith(".") and not spoken.endswith("..."):
        spoken = spoken[:-1] + "..."
    return spoken


def sanitize_spoken_text(original_translated: str, candidate_spoken: str, emotion: str = "neutral") -> str:
    """
    Reject hallucinated paraphrases from LLM output: keep only natural punctuation / inline breath cues
    whose core word sequence faithfully matches original_translated.
    """
    orig_clean = clean_text_for_tts(original_translated)
    cand_clean = clean_text_for_tts(candidate_spoken)
    if not cand_clean:
        return format_spoken_phrasing(orig_clean, emotion)

    def _word_tokens(s: str) -> List[str]:
        no_tags = _INLINE_TAG_RE.sub(" ", s)
        return re.findall(r"[^\W\d_]+|\d+", no_tags.lower(), flags=re.UNICODE)

    orig_words = _word_tokens(orig_clean)
    cand_words = _word_tokens(cand_clean)
    if not orig_words:
        return orig_clean
    if not cand_words:
        return format_spoken_phrasing(orig_clean, emotion)

    # Ensure word count & overlap remain faithful to approved subtitle
    len_diff = abs(len(cand_words) - len(orig_words)) / float(max(1, len(orig_words)))
    if len_diff > 0.25:
        return format_spoken_phrasing(orig_clean, emotion)

    orig_set = set(orig_words)
    overlap = sum(1 for w in cand_words if w in orig_set) / float(max(1, len(orig_words)))
    if overlap < 0.72:
        return format_spoken_phrasing(orig_clean, emotion)

    return cand_clean


def _estimate_f0_hz(frame: np.ndarray, sr: int) -> Optional[float]:
    if len(frame) < int(0.03 * sr):
        return None
    centered = frame - float(np.mean(frame))
    rms = float(np.sqrt(np.mean(centered * centered)))
    if rms < 0.008:
        return None
    # Autocorrelation pitch estimation in human speech range [75 Hz, 380 Hz]
    win = np.hanning(len(centered)).astype(np.float32)
    sig = centered * win
    n = len(sig)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    spec = np.fft.rfft(sig, n=nfft)
    acf = np.fft.irfft(spec * np.conj(spec), n=nfft)[:n]
    if acf[0] <= 1e-9:
        return None
    acf = acf / acf[0]
    min_lag = max(1, int(sr / 380))
    max_lag = min(n - 1, int(sr / 75))
    if max_lag <= min_lag + 2:
        return None
    sub = acf[min_lag:max_lag]
    peak_idx = int(np.argmax(sub))
    if float(sub[peak_idx]) < 0.35:
        return None
    return float(sr) / float(min_lag + peak_idx)


def _load_mono_wav_float(wav_path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = int(wf.getframerate())
        ch = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        raw = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return np.zeros(0, dtype=np.float32), sr
    if ch > 1 and len(arr) >= ch:
        usable = (len(arr) // ch) * ch
        arr = arr[:usable].reshape(-1, ch).mean(axis=1)
    return arr, sr


def analyze_segments_acoustic(
    wav_path: Optional[Path],
    segments: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Fast local numpy prosody extractor using vocals stem (or extracted original WAV) + subtitle punctuation.
    Runs 100% offline with zero network calls or heavy dependencies.
    """
    samples = np.zeros(0, dtype=np.float32)
    sr = 44100
    if wav_path and wav_path.is_file() and wav_path.stat().st_size > 44:
        try:
            samples, sr = _load_mono_wav_float(wav_path)
        except Exception as exc:
            logger.debug("Acoustic WAV load failed (%s): %s", wav_path, exc)

    metrics: Dict[str, Dict[str, Any]] = {}
    rms_values: List[float] = []
    f0_values: List[float] = []

    for seg in segments:
        sid = str(seg["id"])
        start_idx = max(0, int((int(seg["start_ms"]) / 1000.0) * sr))
        end_idx = min(len(samples), max(start_idx + 1, int((int(seg["end_ms"]) / 1000.0) * sr)))
        sl = samples[start_idx:end_idx] if len(samples) > 0 and start_idx < len(samples) else np.zeros(0, dtype=np.float32)

        rms = float(np.sqrt(np.mean(sl * sl))) if len(sl) > 0 else 0.0
        activity = 0.65
        f0 = None
        if len(sl) > int(0.08 * sr):
            hop = max(1, int(0.025 * sr))
            usable = (len(sl) // hop) * hop
            if usable >= hop:
                win_rms = np.sqrt(np.mean(sl[:usable].reshape(-1, hop) ** 2, axis=1))
                thr = max(0.006, float(np.max(win_rms)) * 0.18)
                activity = float(np.mean(win_rms > thr))
            mid = len(sl) // 2
            half = min(int(0.06 * sr), mid)
            f0 = _estimate_f0_hz(sl[max(0, mid - half) : min(len(sl), mid + half)], sr)

        if rms > 0.004:
            rms_values.append(rms)
        if f0 is not None:
            f0_values.append(f0)
        metrics[sid] = {"rms": rms, "f0": f0, "activity": activity}

    ref_rms = float(np.percentile(rms_values, 55)) if rms_values else 0.04
    ref_f0 = float(np.median(f0_values)) if f0_values else 185.0

    results: Dict[str, Dict[str, Any]] = {}
    for seg in segments:
        sid = str(seg["id"])
        tr_text = (seg.get("translated_text") or "").strip()
        src_text = (seg.get("source_text") or "").strip()
        m = metrics[sid]
        rms = float(m["rms"])
        f0 = m["f0"]
        activity = float(m["activity"])

        rel_rms = (rms / max(1e-5, ref_rms)) if rms > 0.002 else 1.0
        rel_db = 20.0 * math.log10(max(0.2, min(4.0, rel_rms)))
        semi_diff = 0.0
        if f0 is not None and ref_f0 > 40.0:
            semi_diff = 12.0 * math.log2(max(0.5, min(2.0, f0 / ref_f0)))

        combined_punct = f"{src_text} {tr_text}"
        emo = "neutral"
        if "!" in combined_punct and "?" in combined_punct:
            emo = "surprised"
        elif rel_db >= 4.0 and ("!" in combined_punct or semi_diff < 1.5):
            emo = "angry"
        elif rel_db >= 2.2 or ("!" in combined_punct and activity > 0.65):
            emo = "cheerful" if semi_diff >= 0.0 else "tense"
        elif rel_db <= -5.5 and rms > 0.001:
            emo = "whisper"
        elif ("..." in combined_punct or "…" in combined_punct or semi_diff <= -1.6) and activity < 0.65:
            emo = "sad"
        elif activity >= 0.80 and ("?" in combined_punct):
            emo = "tense"
        elif rel_db <= -2.0 and activity < 0.58:
            emo = "calm"

        preset = EMOTION_PRESETS[emo]
        pitch_semi = (preset["pitch_bias"] * 0.65) + max(-0.70, min(0.85, semi_diff * 0.30))
        pitch_semi = round(max(-1.2, min(1.3, pitch_semi)), 3)

        pace_adj = 1.0 + max(-0.04, min(0.04, (activity - 0.65) * 0.14))
        deliv_rate = round(max(0.92, min(1.06, preset["rate_bias"] * pace_adj)), 3)

        gain = preset["energy_bias"] * max(0.90, min(1.10, rel_rms ** 0.20))
        gain = round(max(0.66, min(1.35, gain)), 3)

        results[sid] = {
            "emotion": emo,
            "emotion_vi": preset["label_vi"],
            "spoken_text": format_spoken_phrasing(tr_text, emo),
            "temperature": preset["temperature"],
            "top_k": preset["top_k"],
            "top_p": preset["top_p"],
            "pitch_semitones": pitch_semi,
            "delivery_rate": deliv_rate,
            "energy_gain": gain,
            "emotion_db": float(preset.get("emotion_db", 0.0)),
            "style": preset["style"],
            "source": "acoustic",
            "custom_spoken": False,
            "_rel_db": round(rel_db, 1),
            "_activity": round(activity, 2),
        }
    return results


def _prepare_compact_mp3(audio_path: Path, out_mp3: Path, max_mb: float = 14.0) -> Optional[Path]:
    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        return None
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(audio_path),
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        "24k",
        str(out_mp3),
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=180, shell=False)
    if proc.returncode == 0 and out_mp3.is_file() and out_mp3.stat().st_size <= max_mb * 1024 * 1024:
        return out_mp3
    return None


def _enrich_with_gemini_prosody(
    *,
    api_key: str,
    model_name: str,
    auto_fallback: bool,
    segments: List[Dict[str, Any]],
    acoustic_map: Dict[str, Dict[str, Any]],
    vocals_wav_path: Optional[Path],
    temp_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    from pydantic import BaseModel, Field as PydanticField
    from app.providers.gemini_provider import _build_client, _run_with_model_fallback

    class _SegProsodyOut(BaseModel):
        segment_id: str
        emotion: str = PydanticField(description="One of: neutral, cheerful, surprised, tense, angry, sad, whisper, calm")
        pitch_semitones: float = PydanticField(default=0.0, description="Pitch inflection in [-0.9, 1.0]")
        delivery_rate: float = PydanticField(default=1.0, description="Delivery pace factor in [0.90, 1.12]")
        energy_gain: float = PydanticField(default=1.0, description="Volume dynamics factor in [0.85, 1.16]")
        spoken_text: str = PydanticField(description="Exact translated words with natural comma/ellipsis/exclamation cues for natural speech")

    class _BatchProsodyOut(BaseModel):
        items: List[_SegProsodyOut] = PydanticField(default_factory=list)

    client = _build_client(api_key=api_key)
    uploaded = None
    compact_mp3 = temp_dir / "prosody_vocals_preview.mp3"
    if vocals_wav_path and vocals_wav_path.is_file():
        mp3_ok = _prepare_compact_mp3(vocals_wav_path, compact_mp3)
        if mp3_ok:
            try:
                uploaded = client.files.upload(file=str(mp3_ok))
            except Exception as exc:
                logger.debug("Gemini vocals upload skipped (%s), using text+acoustic mode", exc)
                uploaded = None

    try:
        batch_size = 45
        for start in range(0, len(segments), batch_size):
            batch = segments[start : start + batch_size]
            payload = [
                {
                    "segment_id": str(s["id"]),
                    "start_s": round(int(s["start_ms"]) / 1000.0, 2),
                    "end_s": round(int(s["end_ms"]) / 1000.0, 2),
                    "source_text": (s.get("source_text") or "").strip(),
                    "translated_text": (s.get("translated_text") or "").strip(),
                    "acoustic_hint": {
                        "rel_db": acoustic_map[str(s["id"])].get("_rel_db", 0.0),
                        "activity": acoustic_map[str(s["id"])].get("_activity", 0.65),
                        "prelim_emotion": acoustic_map[str(s["id"])]["emotion"],
                    },
                }
                for s in batch
            ]
            instruction = (
                "Bạn là đạo diễn lồng tiếng (Voice Director) cho phim lồng tiếng 1 người dẫn chuyện xuyên suốt.\n"
                "Nhiệm vụ: Nghe giọng gốc trong file đính kèm (nếu có) và phân tích ngữ cảnh + acoustic_hint của từng câu "
                "để gán CẢM XÚC, NHỊP ĐIỆU, CAO ĐỘ, VÀ CÁCH NGẮT CÂU TỰ NHIÊN cho VieNeu-TTS sao cho nghe diễn cảm như nhân vật đang nói thật, KHÔNG đọc đều đều như văn xuôi.\n"
                "QUY TẮC BẮT BUỘC:\n"
                "1. TUYỆT ĐỐI giữ nguyên 100% ý nghĩa và từ ngữ của `translated_text`; KHÔNG dịch lại, KHÔNG thêm/bớt ý hay đổi đại từ.\n"
                "2. Trong `spoken_text`, chỉ điều chỉnh dấu phẩy (,), dấu chấm lửng (...), dấu chấm than (!), chấm hỏi (?) để tạo nhịp thở/ngừng tự nhiên; chỉ thêm `[cười]` hoặc `[thở dài]` đầu câu nếu audio gốc thực sự cười/thở dài rõ.\n"
                "3. `emotion` chỉ dùng đúng một trong: neutral, cheerful, surprised, tense, angry, sad, whisper, calm.\n"
                "4. `pitch_semitones` trong [-0.9, 1.0], `delivery_rate` trong [0.90, 1.12], `energy_gain` trong [0.85, 1.16]."
            )
            contents: Any = [uploaded, instruction + "\n\n" + json.dumps(payload, ensure_ascii=False)] if uploaded else (
                instruction + "\n\n" + json.dumps(payload, ensure_ascii=False)
            )
            from google.genai import types

            def _call(cand_model: str):
                resp = client.models.generate_content(
                    model=cand_model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=_BatchProsodyOut,
                        temperature=0.25,
                    ),
                )
                parsed = getattr(resp, "parsed", None)
                if parsed is None:
                    parsed = _BatchProsodyOut.model_validate_json(resp.text)
                return parsed

            parsed_batch, _ = _run_with_model_fallback(model_name, _call, auto_fallback=auto_fallback)
            seg_by_id = {str(s["id"]): s for s in batch}
            for item in parsed_batch.items:
                sid = str(item.segment_id)
                if sid not in acoustic_map or sid not in seg_by_id:
                    continue
                emo = (item.emotion or "neutral").strip().lower()
                if emo not in EMOTION_PRESETS:
                    emo = acoustic_map[sid]["emotion"]
                preset = EMOTION_PRESETS[emo]
                orig_tr = str(seg_by_id[sid].get("translated_text") or "")
                safe_spoken = sanitize_spoken_text(orig_tr, item.spoken_text, emo)
                acoustic_map[sid].update(
                    {
                        "emotion": emo,
                        "emotion_vi": preset["label_vi"],
                        "spoken_text": safe_spoken,
                        "temperature": preset["temperature"],
                        "top_k": preset["top_k"],
                        "top_p": preset["top_p"],
                        "pitch_semitones": round(max(-1.2, min(1.3, float(item.pitch_semitones))), 3),
                        "delivery_rate": round(max(0.92, min(1.06, float(item.delivery_rate))), 3),
                        "energy_gain": round(max(0.68, min(1.35, float(item.energy_gain))), 3),
                        "emotion_db": float(preset.get("emotion_db", 0.0)),
                        "style": preset["style"],
                        "source": "gemini+acoustic",
                    }
                )
    finally:
        if uploaded is not None and getattr(uploaded, "name", None):
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass
        compact_mp3.unlink(missing_ok=True)
    return acoustic_map


def analyze_project_prosody(
    db: Any,
    *,
    segments: List[Dict[str, Any]],
    vocals_wav_path: Optional[Path],
    source_wav_path: Optional[Path],
    temp_dir: Path,
    use_gemini: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Produce complete per-segment expressive prosody for a project.
    Runs local acoustic analysis first, then enriches optionally with Gemini when API key exists
    (failing cleanly back to local acoustic prosody so offline Local TTS always works).
    """
    if not segments:
        return {}
    ref_wav = vocals_wav_path if (vocals_wav_path and vocals_wav_path.is_file()) else source_wav_path
    prosody_map = analyze_segments_acoustic(ref_wav, segments)

    if use_gemini:
        try:
            from app.security.secrets import get_gemini_api_key
            from app.services.settings_service import get_provider_config

            api_key = get_gemini_api_key()
            if api_key:
                cfg = get_provider_config(db)
                model_name = str(cfg.get("gemini_translation_model") or "gemini-4-helium")
                auto_fallback = bool(cfg.get("gemini_auto_model_fallback", True))
                prosody_map = _enrich_with_gemini_prosody(
                    api_key=api_key,
                    model_name=model_name,
                    auto_fallback=auto_fallback,
                    segments=segments,
                    acoustic_map=prosody_map,
                    vocals_wav_path=ref_wav,
                    temp_dir=temp_dir,
                )
        except Exception as exc:
            logger.info("Gemini expressive prosody skipped (using local acoustic prosody): %s", exc)

    # Strip internal scratch keys before saving to JSON
    for val in prosody_map.values():
        val.pop("_rel_db", None)
        val.pop("_activity", None)
    return prosody_map
