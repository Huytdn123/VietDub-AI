"""FFmpeg-based audio duration synchronization, dialogue ducking mix, and MP4/audio export for Dubbing."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import get_ffmpeg_path, get_ffprobe_path, get_settings
from app.media.ffmpeg import MediaProcessingError, probe_media

_WIN_BG_FLAGS = 0x00004000 | 0x08000000 if os.name == "nt" else 0


def _read_wav_header_fast(audio_path: Path) -> Optional[Dict[str, Any]]:
    """Read PCM WAV metadata in ~0.05ms using stdlib wave (avoids spawning ffprobe.exe on Windows)."""
    if audio_path.suffix.lower() != ".wav":
        return None
    try:
        with wave.open(str(audio_path), "rb") as wf:
            n_channels = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            sr = int(wf.getframerate())
            n_frames = int(wf.getnframes())
            if sr <= 0 or n_channels <= 0:
                return None
            dur_ms = max(1, int(round((n_frames / float(sr)) * 1000.0)))
            return {
                "duration_ms": dur_ms,
                "sample_rate": sr,
                "channels": n_channels,
                "sampwidth": sampwidth,
                "n_frames": n_frames,
            }
    except Exception:
        return None


def _require_ffmpeg() -> str:
    exe = get_ffmpeg_path()
    if not exe:
        raise MediaProcessingError("Không tìm thấy FFmpeg trên hệ thống.")
    return exe


def _require_ffprobe() -> str:
    exe = get_ffprobe_path()
    if not exe:
        raise MediaProcessingError("Không tìm thấy FFprobe trên hệ thống.")
    return exe


def measure_audio_info(audio_path: Path) -> Dict[str, Any]:
    """Measure exact duration_ms, sample_rate, and channels (fast stdlib wave for WAV, ffprobe fallback)."""
    if not audio_path.is_file():
        raise MediaProcessingError(f"Không tìm thấy file âm thanh: {audio_path}")
    fast = _read_wav_header_fast(audio_path)
    if fast is not None:
        return {
            "duration_ms": fast["duration_ms"],
            "sample_rate": fast["sample_rate"],
            "channels": fast["channels"],
        }
    ffprobe = _require_ffprobe()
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
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        creationflags=_WIN_BG_FLAGS,
        shell=False,
    )
    if proc.returncode != 0:
        raise MediaProcessingError(f"FFprobe lỗi đọc audio {audio_path.name}: {proc.stderr[-300:]}")
    data = json.loads(proc.stdout or "{}")
    fmt = data.get("format") or {}
    astreams = [s for s in (data.get("streams") or []) if s.get("codec_type") == "audio"]
    if not astreams:
        raise MediaProcessingError(f"File {audio_path.name} không chứa stream âm thanh.")
    dur_sec = float(fmt.get("duration") or astreams[0].get("duration") or 0.0)
    sr = int(astreams[0].get("sample_rate") or 48000)
    ch = int(astreams[0].get("channels") or 1)
    return {
        "duration_ms": max(1, int(round(dur_sec * 1000.0))),
        "sample_rate": sr,
        "channels": ch,
    }


def _build_tempo_filter(rate: float, pitch_semitones: float = 0.0) -> str:
    """Build formant-preserving rubberband filter for speaking tempo & emotional pitch inflection."""
    r = max(0.5, min(2.0, float(rate)))
    semi = max(-2.0, min(2.0, float(pitch_semitones or 0.0)))
    pitch_scale = 2.0 ** (semi / 12.0)
    return f"rubberband=tempo={r:.4f}:pitch={pitch_scale:.5f}:formant=preserved:pitchq=quality"


def _build_atempo_fallback(rate: float) -> str:
    r = max(0.25, min(4.0, float(rate)))
    parts: List[str] = []
    while r > 2.0:
        parts.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        parts.append("atempo=0.5")
        r /= 0.5
    parts.append(f"atempo={r:.4f}")
    return ",".join(parts)


def time_stretch_wav(
    src_wav: Path,
    dst_wav: Path,
    rate: float,
    *,
    pitch_semitones: float = 0.0,
) -> Path:
    """Apply formant-preserving time stretch & pitch inflection via FFmpeg rubberband (fallback atempo)."""
    ffmpeg = _require_ffmpeg()
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if abs(rate - 1.0) < 0.015 and abs(pitch_semitones) < 0.08:
        shutil.copyfile(str(src_wav), str(dst_wav))
        return dst_wav

    for filter_str in (_build_tempo_filter(rate, pitch_semitones), _build_atempo_fallback(rate)):
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src_wav),
            "-af",
            filter_str,
            "-ar",
            "48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            creationflags=_WIN_BG_FLAGS,
            shell=False,
        )
        if proc.returncode == 0 and dst_wav.is_file() and dst_wav.stat().st_size > 44:
            return dst_wav

    raise MediaProcessingError("Không thể chỉnh tốc độ phát audio bằng FFmpeg.")


def sync_segment_audio(
    raw_wav: Path,
    synced_wav: Path,
    *,
    start_ms: int,
    end_ms: int,
    next_start_ms: Optional[int] = None,
    requested_rate: float = 1.0,
    pitch_semitones: float = 0.0,
    max_auto_speed: float = 1.25,
    rate_locked: bool = False,
) -> Dict[str, Any]:
    """
    Synchronize a synthesized segment WAV to its subtitle slot [start_ms, end_ms].
    - Shorter audio keeps natural timing (silence fills gap when assembled).
    - Longer audio speeds up gently via rubberband/atempo up to max_auto_speed (default 1.25x).
    - Never cuts trailing words; returns OVERFLOW warning if still longer than slot.
    """
    raw_info = measure_audio_info(raw_wav)
    raw_dur_ms = int(raw_info["duration_ms"])
    slot_ms = max(120, int(end_ms) - int(start_ms))
    # Borrow up to 450 ms of silent trailing gap before rushing speech with time-stretching
    slack_ms = 0
    if next_start_ms is not None and int(next_start_ms) > int(end_ms) + 80:
        slack_ms = min(450, int(next_start_ms) - int(end_ms) - 80)
    effective_slot_ms = slot_ms + slack_ms

    rate = max(0.75, min(float(max_auto_speed), float(requested_rate or 1.0)))
    if not rate_locked and raw_dur_ms > effective_slot_ms:
        needed = raw_dur_ms / float(effective_slot_ms)
        if needed > rate:
            rate = min(float(max_auto_speed), needed)

    synced_wav.parent.mkdir(parents=True, exist_ok=True)
    if abs(rate - 1.0) >= 0.015 or abs(pitch_semitones) >= 0.08:
        time_stretch_wav(raw_wav, synced_wav, rate, pitch_semitones=pitch_semitones)
    else:
        raw_hdr = _read_wav_header_fast(raw_wav)
        if raw_hdr and raw_hdr["sample_rate"] == 48000 and raw_hdr["channels"] == 1 and raw_hdr["sampwidth"] == 2:
            if raw_wav.resolve() != synced_wav.resolve():
                shutil.copyfile(str(raw_wav), str(synced_wav))
        else:
            # Normalize cleanly to 48kHz mono PCM for mixing consistency
            ffmpeg = _require_ffmpeg()
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                str(raw_wav),
                "-ar",
                "48000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(synced_wav),
            ]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                creationflags=_WIN_BG_FLAGS,
                shell=False,
            )
            if proc.returncode != 0 or not synced_wav.is_file():
                shutil.copyfile(str(raw_wav), str(synced_wav))

    synced_info = measure_audio_info(synced_wav)
    synced_dur_ms = int(synced_info["duration_ms"])
    eff_start = int(start_ms)
    eff_end = eff_start + synced_dur_ms

    warning: Optional[str] = None
    if synced_dur_ms > effective_slot_ms + 120:
        overflow_ms = synced_dur_ms - effective_slot_ms
        warning = (
            f"OVERFLOW: Audio dài hơn phụ đề {overflow_ms} ms "
            f"(đã tự điều chỉnh tối đa {rate:.2f}x mà không cắt mất cuối câu)."
        )
    elif next_start_ms is not None and eff_end > next_start_ms + 80:
        overlap_ms = eff_end - next_start_ms
        warning = f"OVERLAP: Audio tràn sang câu kế tiếp {overlap_ms} ms."

    return {
        "raw_duration_ms": raw_dur_ms,
        "audio_duration_ms": synced_dur_ms,
        "effective_start_ms": eff_start,
        "effective_end_ms": eff_end,
        "playback_rate": round(rate, 3),
        "sync_warning": warning,
        "sample_rate": synced_info["sample_rate"],
        "channels": synced_info["channels"],
    }


def _mix_segment_batch(
    batch: List[Dict[str, Any]],
    out_wav: Path,
    total_duration_ms: int,
) -> Path:
    """Render up to 20 positioned segments into one stem WAV without exceeding Windows CLI limits."""
    ffmpeg = _require_ffmpeg()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    dur_sec = max(0.5, total_duration_ms / 1000.0)

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-t",
        f"{dur_sec:.3f}",
        "-i",
        "anullsrc=r=48000:cl=stereo",
    ]
    filter_parts: List[str] = ["[0:a]anull[base]"]
    mix_labels: List[str] = ["[base]"]

    for idx, item in enumerate(batch, start=1):
        cmd.extend(["-i", str(item["path"])])
        delay_ms = max(0, int(item["start_ms"]))
        vol = max(0.0, min(3.0, float(item.get("volume", 1.0))))
        lbl = f"[seg{idx}]"
        filter_parts.append(
            f"[{idx}:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"volume={vol:.3f},adelay={delay_ms}|{delay_ms}{lbl}"
        )
        mix_labels.append(lbl)

    filter_parts.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[out]")
    cmd.extend([
        "-filter_complex",
        ";".join(filter_parts),
        "-map",
        "[out]",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        creationflags=_WIN_BG_FLAGS,
        shell=False,
    )
    if proc.returncode != 0 or not out_wav.is_file():
        raise MediaProcessingError(f"Không thể ghép track giọng lồng tiếng: {proc.stderr[-500:]}")
    return out_wav


def _compute_active_rms_gain(
    wav_path: Path,
    *,
    target_dbfs: float = -19.5,
    min_gain: float = 0.55,
    max_gain: float = 2.0,
    peak_ceiling: float = 0.92,
) -> float:
    """Compute a peak-safe gain factor so active speech RMS matches target_dbfs uniformly across voices."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getnchannels() not in (1, 2):
                return 1.0
            ch = wf.getnchannels()
            n_frames = wf.getnframes()
            if n_frames <= 0:
                return 1.0
            raw = wf.readframes(n_frames)
        if not raw:
            return 1.0
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch == 2:
            mono = arr.reshape(-1, 2).mean(axis=1)
        else:
            mono = arr
        peak = float(np.max(np.abs(mono))) if mono.size else 0.0
        if peak < 1e-4:
            return 1.0
        # Measure active speech energy (ignore silence & low-level pauses)
        thresh = max(0.01, peak * 0.08)
        active = mono[np.abs(mono) >= thresh]
        if active.size < 16:
            active = mono
        rms = float(np.sqrt(np.mean(active * active)))
        if rms < 1e-5:
            return 1.0
        target_rms = 10.0 ** (target_dbfs / 20.0)
        gain = target_rms / rms
        gain = max(min_gain, min(max_gain, gain))
        # Enforce peak ceiling to prevent clipping
        peak_safe = peak_ceiling / peak
        return float(min(gain, peak_safe))
    except Exception:
        return 1.0


def _build_dialogue_track_numpy(
    valid: List[Dict[str, Any]],
    dialogue_wav: Path,
    total_duration_ms: int,
) -> bool:
    """
    Stream-mix arbitrary numbers of 48kHz PCM16 WAV segments directly into one stereo 48kHz PCM16 WAV
    using bounded 10s NumPy windows (~4 MB peak RAM, zero intermediate stem files, zero FFmpeg spawns).
    Normalizes active speech RMS across segments so every sentence and speaker sits at even loudness.
    Returns False cleanly if any segment is non-48kHz/non-PCM16 so caller can fall back to FFmpeg.
    """
    target_sr = 48000
    segments_meta: List[Tuple[Path, int, int, int, float]] = []  # (path, start_f, end_f, ch, vol)
    for item in valid:
        p = Path(item["path"])
        hdr = _read_wav_header_fast(p)
        if hdr is None or hdr["sample_rate"] != target_sr or hdr["sampwidth"] != 2 or hdr["channels"] not in (1, 2):
            return False
        start_f = max(0, int(round(int(item["start_ms"]) * (target_sr / 1000.0))))
        n_f = int(hdr["n_frames"])
        if n_f <= 0:
            continue
        user_vol = max(0.0, min(3.0, float(item.get("volume", 1.0))))
        emo_db = max(-4.0, min(3.0, float(item.get("emotion_db", 0.0))))
        emo_gain = 10.0 ** (emo_db / 20.0)
        # Normalize base loudness evenly to -19.5 dBFS, then apply controlled emotion dynamics
        norm_gain = _compute_active_rms_gain(p, peak_ceiling=0.95 / max(1.0, emo_gain)) if user_vol > 0.0 else 1.0
        vol = max(0.0, min(3.0, user_vol * norm_gain * emo_gain))
        segments_meta.append((p, start_f, start_f + n_f, int(hdr["channels"]), vol))

    total_frames = max(target_sr // 2, int(round(max(500, total_duration_ms) * (target_sr / 1000.0))))
    if segments_meta:
        total_frames = max(total_frames, max(x[2] for x in segments_meta))

    segments_meta.sort(key=lambda x: x[1])
    chunk_frames = target_sr * 10  # 10s windows (~3.8 MB stereo float32)
    tmp_out = dialogue_wav.with_suffix(".tmp.wav")

    # Pre-bucket segments into windows they overlap so inner loop stays O(N)
    num_chunks = (total_frames + chunk_frames - 1) // chunk_frames
    buckets: List[List[Tuple[Path, int, int, int, float]]] = [[] for _ in range(num_chunks)]
    for meta in segments_meta:
        c0 = max(0, meta[1] // chunk_frames)
        c1 = min(num_chunks - 1, (meta[2] - 1) // chunk_frames)
        for ci in range(c0, c1 + 1):
            buckets[ci].append(meta)

    try:
        with wave.open(str(tmp_out), "wb") as out_wf:
            out_wf.setnchannels(2)
            out_wf.setsampwidth(2)
            out_wf.setframerate(target_sr)
            for ci in range(num_chunks):
                win_start = ci * chunk_frames
                win_end = min(total_frames, win_start + chunk_frames)
                win_len = win_end - win_start
                b_items = buckets[ci]
                if not b_items:
                    out_wf.writeframes(np.zeros(win_len * 2, dtype=np.int16).tobytes())
                    continue
                buf = np.zeros((win_len, 2), dtype=np.float32)
                for p, s_f, e_f, ch, vol in b_items:
                    if vol <= 0.0:
                        continue
                    ov_s = max(win_start, s_f)
                    ov_e = min(win_end, e_f)
                    if ov_e <= ov_s:
                        continue
                    seg_off = ov_s - s_f
                    read_n = ov_e - ov_s
                    with wave.open(str(p), "rb") as in_wf:
                        if seg_off > 0:
                            in_wf.setpos(seg_off)
                        raw_bytes = in_wf.readframes(read_n)
                    if not raw_bytes:
                        continue
                    arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) * (vol / 32768.0)
                    actual_n = arr.size // ch
                    if actual_n <= 0:
                        continue
                    dst_s = ov_s - win_start
                    dst_e = dst_s + actual_n
                    if ch == 1:
                        # Match FFmpeg aformat=channel_layouts=stereo equal-power pan law (-3.01 dB per channel)
                        mono_stereo = arr[:actual_n] * 0.70710678
                        buf[dst_s:dst_e, 0] += mono_stereo
                        buf[dst_s:dst_e, 1] += mono_stereo
                    else:
                        buf[dst_s:dst_e, :] += arr[: actual_n * 2].reshape(actual_n, 2)
                pcm = (np.clip(buf, -1.0, 1.0) * 32767.0).astype(np.int16)
                out_wf.writeframes(pcm.tobytes())
        os.replace(str(tmp_out), str(dialogue_wav))
        return True
    except Exception:
        tmp_out.unlink(missing_ok=True)
        return False


def build_dialogue_track_wav(
    items: List[Dict[str, Any]],
    dialogue_wav: Path,
    *,
    total_duration_ms: int,
    temp_dir: Path,
) -> Path:
    """Assemble arbitrarily many dubbed segments into one stereo 48kHz dialogue WAV safely."""
    valid = [x for x in items if Path(x["path"]).is_file()]
    dialogue_wav.parent.mkdir(parents=True, exist_ok=True)
    dur_sec = max(0.5, total_duration_ms / 1000.0)

    if not valid:
        ffmpeg = _require_ffmpeg()
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-t",
            f"{dur_sec:.3f}",
            "-i",
            "anullsrc=r=48000:cl=stereo",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(dialogue_wav),
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=60, creationflags=_WIN_BG_FLAGS, shell=False)
        return dialogue_wav

    # Fast zero-temp-file windowed NumPy mixer (falls back to FFmpeg only for non-48kHz/non-PCM16 inputs)
    if _build_dialogue_track_numpy(valid, dialogue_wav, total_duration_ms):
        return dialogue_wav

    ffmpeg = _require_ffmpeg()
    batch_size = 18
    if len(valid) <= batch_size:
        return _mix_segment_batch(valid, dialogue_wav, total_duration_ms)

    stems: List[Path] = []
    temp_dir.mkdir(parents=True, exist_ok=True)
    try:
        for b_idx in range(0, len(valid), batch_size):
            stem_out = temp_dir / f"stem_{b_idx // batch_size}.wav"
            _mix_segment_batch(valid[b_idx : b_idx + batch_size], stem_out, total_duration_ms)
            stems.append(stem_out)

        cmd = [ffmpeg, "-y"]
        for st in stems:
            cmd.extend(["-i", str(st)])
        labels = "".join(f"[{i}:a]" for i in range(len(stems)))
        cmd.extend([
            "-filter_complex",
            f"{labels}amix=inputs={len(stems)}:duration=first:normalize=0[out]",
            "-map",
            "[out]",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(dialogue_wav),
        ])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            creationflags=_WIN_BG_FLAGS,
            shell=False,
        )
        if proc.returncode != 0 or not dialogue_wav.is_file():
            raise MediaProcessingError(f"Không thể tổng hợp dialogue track: {proc.stderr[-500:]}")
        return dialogue_wav
    finally:
        for st in stems:
            st.unlink(missing_ok=True)


def extract_audio_for_separation(
    source_video_path: Path,
    output_wav: Path,
    *,
    selected_audio_stream: Optional[int] = None,
) -> Path:
    """Extract 44.1 kHz stereo PCM16 WAV from source media for UVR vocal separation."""
    ffmpeg = _require_ffmpeg()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    map_stream = f"0:{int(selected_audio_stream)}" if selected_audio_stream is not None else "0:a:0"
    tmp_out = output_wav.with_suffix(".tmp.wav")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(source_video_path),
        "-map",
        map_stream,
        "-vn",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(tmp_out),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        creationflags=_WIN_BG_FLAGS,
        shell=False,
    )
    if proc.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size <= 44:
        raise MediaProcessingError(f"Không thể trích audio nguồn để tách giọng gốc: {proc.stderr[-400:]}")
    os.replace(str(tmp_out), str(output_wav))
    return output_wav


def mix_dubbing_audio(
    *,
    source_video_path: Optional[Path],
    dialogue_wav: Path,
    mixed_out_wav: Path,
    mix_settings: Dict[str, Any],
    total_duration_ms: int = 0,
    instrumental_wav_path: Optional[Path] = None,
) -> Path:
    """
    Mix dubbed dialogue WAV with original background audio (music/SFX ducked).
    Uses AI-separated clean instrumental stem when available so original vocals are removed completely;
    falls back cleanly to FFmpeg stereo/formant suppression if no stem exists.
    """
    ffmpeg = _require_ffmpeg()
    mixed_out_wav.parent.mkdir(parents=True, exist_ok=True)

    source_mode = str(mix_settings.get("source_mode") or "vocal_removed_bg")
    # Internal calibration so 100% (1.0) dialogue cuts clearly above music/SFX beds without clipping
    dialogue_gain_boost = 1.65
    tts_vol = max(0.0, min(4.95, float(mix_settings.get("tts_volume", 1.0)) * dialogue_gain_boost))
    bg_vol = max(0.0, min(2.0, float(mix_settings.get("bg_volume", 0.8))))
    sfx_vol = max(0.0, min(2.0, float(mix_settings.get("sfx_volume", 0.8))))
    # Blend music/SFX bed control faithfully against original background bed
    effective_bg = max(0.0, min(2.0, (bg_vol + sfx_vol) * 0.5))
    ducking_enabled = bool(mix_settings.get("ducking_enabled", True))
    ducking_db = float(mix_settings.get("ducking_db", -10.0))
    attack_ms = max(5, min(500, int(mix_settings.get("ducking_attack_ms", 80))))
    release_ms = max(20, min(2000, int(mix_settings.get("ducking_release_ms", 220))))
    limiter_enabled = bool(mix_settings.get("limiter_enabled", True))
    selected_stream = mix_settings.get("selected_audio_stream")

    use_separated_stem = (
        source_mode != "tts_only"
        and instrumental_wav_path is not None
        and instrumental_wav_path.is_file()
        and instrumental_wav_path.stat().st_size > 44
    )

    has_src_audio = False
    src_channels = 2
    if use_separated_stem:
        has_src_audio = True
    elif source_video_path and source_video_path.is_file() and source_mode != "tts_only":
        try:
            src_probe = probe_media(source_video_path, verify_subtitle_content=False)
            has_src_audio = src_probe.has_audio and len(src_probe.audio_tracks) > 0
            if has_src_audio:
                matched = next(
                    (t for t in src_probe.audio_tracks if selected_stream is not None and t.index == int(selected_stream)),
                    src_probe.audio_tracks[0],
                )
                src_channels = int(getattr(matched, "channels", 2) or 2)
        except Exception:
            has_src_audio = False

    limiter_chain = ",alimiter=limit=0.95:attack=5:release=50" if limiter_enabled else ""
    out_is_m4a = mixed_out_wav.suffix.lower() == ".m4a"
    out_codec_args = (
        ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
        if out_is_m4a
        else ["-c:a", "pcm_s16le"]
    )

    if not has_src_audio:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(dialogue_wav),
            "-af",
            f"aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,volume={tts_vol:.3f}{limiter_chain}",
            "-ar",
            "48000",
            "-ac",
            "2",
            *out_codec_args,
            str(mixed_out_wav),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            creationflags=_WIN_BG_FLAGS,
            shell=False,
        )
        if proc.returncode != 0 or not mixed_out_wav.is_file():
            raise MediaProcessingError(f"Không thể xử lý audio lồng tiếng: {proc.stderr[-500:]}")
        return mixed_out_wav

    if use_separated_stem:
        bg_input_path = instrumental_wav_path
        map_stream = "0:a:0"
        vocal_filter = ""
    else:
        bg_input_path = source_video_path
        map_stream = f"0:{int(selected_stream)}" if selected_stream is not None else "0:a:0"
        vocal_filter = ""
        if source_mode == "vocal_removed_bg":
            if src_channels >= 2:
                # Fallback when separated stem unavailable: suppress center-panned dialogue
                vocal_filter = "stereotools=mlev=0.05:slev=1.0,"
            else:
                vocal_filter = "equalizer=f=1200:t=q:w=1.2:g=-14,"

    ratio = max(1.5, min(16.0, abs(ducking_db) / 2.2))

    if ducking_enabled and source_mode != "separate_stem":
        filter_complex = (
            f"[{map_stream}]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"{vocal_filter}volume={effective_bg:.3f}[bg_raw];"
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"volume={tts_vol:.3f},asplit=2[tts_sc][tts_mix];"
            f"[bg_raw][tts_sc]sidechaincompress=threshold=0.045:ratio={ratio:.2f}:attack={attack_ms}:release={release_ms}[bg_ducked];"
            f"[bg_ducked][tts_mix]amix=inputs=2:duration=longest:normalize=0"
            f"{limiter_chain}[out]"
        )
    else:
        filter_complex = (
            f"[{map_stream}]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"{vocal_filter}volume={effective_bg:.3f}[bg_raw];"
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo,"
            f"volume={tts_vol:.3f}[tts_mix];"
            f"[bg_raw][tts_mix]amix=inputs=2:duration=longest:normalize=0"
            f"{limiter_chain}[out]"
        )

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(bg_input_path),
        "-i",
        str(dialogue_wav),
        "-filter_complex",
        filter_complex,
        "-map",
        "[out]",
        "-ar",
        "48000",
        "-ac",
        "2",
        *out_codec_args,
        str(mixed_out_wav),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
        creationflags=_WIN_BG_FLAGS,
        shell=False,
    )
    if proc.returncode != 0 or not mixed_out_wav.is_file():
        raise MediaProcessingError(f"FFmpeg trộn audio lồng tiếng thất bại: {proc.stderr[-500:]}")
    return mixed_out_wav


def export_dubbed_audio_file(mixed_wav: Path, output_path: Path, fmt: str = "wav") -> Path:
    ffmpeg = _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = fmt.lower().lstrip(".")
    src_ext = mixed_wav.suffix.lower().lstrip(".")
    if ext == src_ext and ext in {"wav", "m4a"}:
        if mixed_wav.resolve() != output_path.resolve():
            shutil.copyfile(str(mixed_wav), str(output_path))
        return output_path
    if ext == "wav":
        c_args = ["-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le"]
    elif ext == "m4a":
        c_args = ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]
    elif ext == "mp3":
        c_args = ["-c:a", "libmp3lame", "-b:a", "192k"]
    else:
        raise MediaProcessingError(f"Định dạng audio export '{fmt}' không được hỗ trợ (hỗ trợ WAV/M4A/MP3).")

    cmd = [ffmpeg, "-y", "-i", str(mixed_wav), "-vn", *c_args, str(output_path)]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        creationflags=_WIN_BG_FLAGS,
        shell=False,
    )
    if proc.returncode != 0 or not output_path.is_file():
        raise MediaProcessingError(f"Xuất audio {ext.upper()} thất bại: {proc.stderr[-400:]}")
    return output_path


def export_dubbed_video_mp4(
    *,
    source_video_path: Path,
    mixed_wav: Path,
    output_path: Path,
    keep_original_audio_track: bool = True,
) -> Dict[str, Any]:
    """Export dubbed MP4 preserving original video stream via -c:v copy when compatible."""
    ffmpeg = _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.resolve() == source_video_path.resolve():
        raise MediaProcessingError("Không được ghi đè file video gốc.")

    src_probe = probe_media(source_video_path, verify_subtitle_content=False)
    src_vcodec = (src_probe.video_codec or "").lower()
    mp4_copy_ok = src_vcodec in {"h264", "hevc", "h265", "mpeg4", "av1", "vp9"}
    v_codec_args = ["-c:v", "copy"] if mp4_copy_ok else ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(source_video_path.resolve()),
        "-i",
        str(mixed_wav.resolve()),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
    ]
    include_orig = keep_original_audio_track and src_probe.has_audio
    if include_orig:
        cmd.extend(["-map", "0:a:0"])

    a0_codec_args = (
        ["-c:a:0", "copy"]
        if mixed_wav.suffix.lower() == ".m4a"
        else ["-c:a:0", "aac", "-b:a:0", "192k"]
    )
    cmd.extend([
        *v_codec_args,
        *a0_codec_args,
        "-metadata:s:a:0",
        "language=vie",
        "-metadata:s:a:0",
        "title=Lồng tiếng Tiếng Việt (VietDub AI)",
        "-disposition:a:0",
        "default",
    ])
    if include_orig:
        orig_codec = (src_probe.audio_tracks[0].codec or "").lower() if src_probe.audio_tracks else ""
        a1_codec = "copy" if orig_codec in {"aac", "mp3", "ac3", "eac3"} else "aac"
        cmd.extend([
            "-c:a:1",
            a1_codec,
            "-metadata:s:a:1",
            "title=Original Audio",
            "-disposition:a:1",
            "0",
        ])

    cmd.extend(["-movflags", "+faststart", "-shortest", str(output_path.resolve())])
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
        creationflags=_WIN_BG_FLAGS,
        shell=False,
    )
    if proc.returncode != 0 or not output_path.is_file():
        output_path.unlink(missing_ok=True)
        raise MediaProcessingError(f"Xuất MP4 lồng tiếng thất bại: {proc.stderr[-600:]}")

    out_probe = probe_media(output_path, verify_subtitle_content=False)
    if not out_probe.video_codec or not out_probe.has_audio:
        raise MediaProcessingError("File MP4 đầu ra thiếu video hoặc audio stream hợp lệ.")

    return {
        "ok": True,
        "output_path": str(output_path),
        "file_size_bytes": output_path.stat().st_size,
        "video_stream_copied": mp4_copy_ok,
        "video_codec": out_probe.video_codec,
        "audio_tracks": [t.__dict__ for t in out_probe.audio_tracks],
        "duration_seconds": out_probe.duration_seconds,
    }
