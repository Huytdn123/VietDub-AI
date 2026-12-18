from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.config import get_ffmpeg_path, get_ffprobe_path

TEXT_SUBTITLE_CODECS = {
    "subrip",
    "srt",
    "ass",
    "ssa",
    "webvtt",
    "mov_text",
    "tx3g",
    "text",
    "ttml",
    "eia_608",
    "eia_708",
    "sami",
    "microdvd",
    "jacosub",
    "mpl2",
    "realtext",
    "subviewer",
    "subviewer1",
    "vplayer",
    "pjs",
    "stl",
}

BITMAP_SUBTITLE_CODECS = {
    "hdmv_pgs_subtitle",
    "dvd_subtitle",
    "dvb_subtitle",
    "xsub",
}

_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")
_FFMPEG_TIME_RE = re.compile(r"out_time_ms=(\d+)")


class MediaProcessingError(RuntimeError):
    """Raised when FFmpeg or FFprobe fails."""


class ExportCancelledError(RuntimeError):
    """Raised when a running FFmpeg export is cancelled."""


@dataclass
class ProbedAudioStream:
    index: int
    codec: Optional[str] = None
    language: Optional[str] = None
    title: Optional[str] = None
    channels: Optional[int] = None
    sample_rate: Optional[int] = None


@dataclass
class ProbedSubtitleStream:
    index: int
    codec: Optional[str] = None
    language: Optional[str] = None
    title: Optional[str] = None
    is_text_based: bool = True
    is_default: bool = False
    is_forced: bool = False
    has_content: bool = True
    cue_count: int = 0
    sample_text: Optional[str] = None


@dataclass
class MediaProbeResult:
    duration_seconds: float
    file_size_bytes: int
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    video_codec: Optional[str] = None
    container_format: str = "mp4"
    audio_tracks: List[ProbedAudioStream] = field(default_factory=list)
    subtitle_tracks: List[ProbedSubtitleStream] = field(default_factory=list)
    has_audio: bool = False
    has_embedded_subtitles: bool = False
    has_valid_subtitle_track: bool = False
    has_burned_in_subtitles: bool = False
    burned_in_sample_texts: List[str] = field(default_factory=list)
    burned_in_avg_confidence: float = 0.0
    burned_in_confidence_level: str = "none"
    burned_in_roi_boxes: List[Dict[str, float]] = field(default_factory=list)
    detected_case: str = "CASE_B_AUDIO_ONLY"


def detect_container_format(video_path: Path, ffprobe_format_name: Optional[str] = None) -> str:
    """Normalize container format (mp4, mkv, mov, avi, webm) using FFprobe format_name and file extension."""
    ext = video_path.suffix.lower().lstrip(".")
    raw = (ffprobe_format_name or "").lower()
    if "webm" in raw and ext == "webm":
        return "webm"
    if "matroska" in raw:
        return "webm" if ext == "webm" else "mkv"
    if "avi" in raw:
        return "avi"
    if "mov" in raw or "mp4" in raw:
        return "mov" if ext == "mov" else "mp4"
    if ext in {"mp4", "mkv", "mov", "avi", "webm"}:
        return ext
    if "webm" in raw:
        return "webm"
    return "mp4"


def _parse_fps(raw_rate: Optional[str]) -> Optional[float]:
    if not raw_rate or raw_rate in {"0/0", "0"}:
        return None
    if "/" in raw_rate:
        num, den = raw_rate.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d > 0 else None
        except ValueError:
            return None
    try:
        return round(float(raw_rate), 3)
    except ValueError:
        return None


def _require_ffprobe() -> str:
    exe = get_ffprobe_path()
    if not exe:
        raise MediaProcessingError("Không tìm thấy FFprobe trên hệ thống. Vui lòng cài đặt FFmpeg.")
    return exe


def _require_ffmpeg() -> str:
    exe = get_ffmpeg_path()
    if not exe:
        raise MediaProcessingError("Không tìm thấy FFmpeg trên hệ thống. Vui lòng cài đặt FFmpeg.")
    return exe


def _inspect_subtitle_track_content(
    video_path: Path,
    stream_index: int,
    codec_name: str,
) -> Tuple[bool, int, Optional[str]]:
    """
    Verify that an embedded text subtitle track actually contains valid, non-empty cues.
    Returns (has_content, cue_count, sample_text).
    """
    from app.media.subtitle_io import parse_subtitle_file

    ext = ".ass" if codec_name in {"ass", "ssa"} else (".vtt" if codec_name == "webvtt" else ".srt")
    try:
        with tempfile.TemporaryDirectory(prefix="vietdub_subprobe_") as tmp_dir:
            out_sub = Path(tmp_dir) / f"track_{stream_index}{ext}"
            extract_subtitle_track(video_path, stream_index, out_sub)
            cues = parse_subtitle_file(out_sub)
            if not cues:
                return False, 0, None
            sample = " ".join(cues[0].original_text.splitlines()).strip()[:120]
            return True, len(cues), sample
    except Exception:
        return False, 0, None


def probe_media(
    video_path: Path,
    *,
    verify_subtitle_content: bool = True,
    detect_burned_in: bool = False,
    force_ocr_probe: bool = False,
    roi_bottom_ratio: float = 0.28,
) -> MediaProbeResult:
    ffprobe = _require_ffprobe()
    if not video_path.is_file():
        raise MediaProcessingError(f"Không tìm thấy file video: {video_path.name}")

    cmd = [
        ffprobe,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, shell=False)
    if proc.returncode != 0:
        raise MediaProcessingError(f"FFprobe không thể đọc file media: {proc.stderr.strip() or 'File lỗi'}")

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProcessingError("FFprobe trả về dữ liệu không hợp lệ") from exc

    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    container_format = detect_container_format(video_path, fmt.get("format_name"))
    duration = float(fmt.get("duration") or 0.0)
    size_bytes = int(fmt.get("size") or video_path.stat().st_size)

    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    video_codec: Optional[str] = None
    audio_tracks: List[ProbedAudioStream] = []
    subtitle_tracks: List[ProbedSubtitleStream] = []

    for stream in streams:
        codec_type = stream.get("codec_type")
        tags = stream.get("tags") or {}
        disposition = stream.get("disposition") or {}
        stream_idx = int(stream.get("index", 0))

        if codec_type == "video" and video_codec is None:
            # Skip attached cover art pictures
            if disposition.get("attached_pic"):
                continue
            video_codec = stream.get("codec_name")
            width = stream.get("width")
            height = stream.get("height")
            fps = _parse_fps(stream.get("r_frame_rate") or stream.get("avg_frame_rate"))
            if duration <= 0 and stream.get("duration"):
                duration = float(stream["duration"])

        elif codec_type == "audio":
            sr = stream.get("sample_rate")
            audio_tracks.append(
                ProbedAudioStream(
                    index=stream_idx,
                    codec=stream.get("codec_name"),
                    language=tags.get("language"),
                    title=tags.get("title"),
                    channels=stream.get("channels"),
                    sample_rate=int(sr) if sr else None,
                )
            )

        elif codec_type == "subtitle":
            codec_name = (stream.get("codec_name") or "").lower()
            is_text = codec_name in TEXT_SUBTITLE_CODECS or (
                bool(codec_name) and codec_name not in BITMAP_SUBTITLE_CODECS and codec_name != "bin_data"
            )
            raw_title = tags.get("title") or tags.get("handler_name")
            if raw_title and raw_title.strip().lower() in {"subtitlehandler", "videohandler", "soundhandler"}:
                raw_title = None
            has_content = False
            cue_count = 0
            sample_text: Optional[str] = None
            if is_text:
                if verify_subtitle_content:
                    has_content, cue_count, sample_text = _inspect_subtitle_track_content(
                        video_path, stream_idx, codec_name
                    )
                else:
                    has_content = True

            subtitle_tracks.append(
                ProbedSubtitleStream(
                    index=stream_idx,
                    codec=codec_name,
                    language=tags.get("language"),
                    title=raw_title,
                    is_text_based=is_text,
                    is_default=bool(disposition.get("default")),
                    is_forced=bool(disposition.get("forced")),
                    has_content=has_content,
                    cue_count=cue_count,
                    sample_text=sample_text,
                )
            )

    has_audio = len(audio_tracks) > 0
    has_valid_subs = any(t.is_text_based and t.has_content for t in subtitle_tracks)
    has_any_subs = len(subtitle_tracks) > 0
    has_burned_in = False
    burned_samples: List[str] = []
    burned_avg_conf = 0.0
    burned_conf_level = "none"
    burned_roi_boxes: List[Dict[str, float]] = []

    if (not has_valid_subs and detect_burned_in) or force_ocr_probe:
        try:
            from app.media.ocr import detect_burned_in_subtitles_quick

            ocr_res = detect_burned_in_subtitles_quick(
                video_path,
                duration_seconds=duration,
                roi_bottom_ratio=roi_bottom_ratio,
            )
            has_burned_in = ocr_res.has_burned_in_subtitles
            burned_samples = ocr_res.sample_texts
            burned_avg_conf = ocr_res.avg_confidence
            burned_conf_level = ocr_res.confidence_level
            burned_roi_boxes = list(ocr_res.detected_roi_boxes or [])
        except Exception:
            has_burned_in = False

    if has_valid_subs:
        detected_case = "CASE_A_SUBTITLE_TRACK"
    elif has_burned_in:
        detected_case = "CASE_C_BURNED_IN_OCR"
    elif has_audio:
        detected_case = "CASE_B_AUDIO_ONLY"
    else:
        detected_case = "CASE_D_SILENT_VIDEO"

    return MediaProbeResult(
        duration_seconds=round(duration, 3),
        file_size_bytes=size_bytes,
        width=width,
        height=height,
        fps=fps,
        video_codec=video_codec,
        container_format=container_format,
        audio_tracks=audio_tracks,
        subtitle_tracks=subtitle_tracks,
        has_audio=has_audio,
        has_embedded_subtitles=has_any_subs,
        has_valid_subtitle_track=has_valid_subs,
        has_burned_in_subtitles=has_burned_in,
        burned_in_sample_texts=burned_samples,
        burned_in_avg_confidence=burned_avg_conf,
        burned_in_confidence_level=burned_conf_level,
        burned_in_roi_boxes=burned_roi_boxes,
        detected_case=detected_case,
    )


def extract_subtitle_track(video_path: Path, stream_index: int, output_path: Path) -> Path:
    ffmpeg = _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-map",
        f"0:{stream_index}",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, shell=False)
    if proc.returncode != 0 or not output_path.is_file():
        raise MediaProcessingError(f"Không thể trích xuất subtitle track #{stream_index}: {proc.stderr[-400:]}")
    return output_path


def extract_audio(
    video_path: Path,
    output_path: Path,
    audio_stream_index: Optional[int] = None,
) -> Path:
    ffmpeg = _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    map_target = f"0:{audio_stream_index}" if audio_stream_index is not None else "0:a:0"
    ext = output_path.suffix.lower()
    if ext == ".mp3":
        codec_args = ["-c:a", "libmp3lame", "-b:a", "64k", "-ac", "1", "-ar", "16000"]
    else:
        codec_args = ["-c:a", "pcm_s16le", "-ac", "1", "-ar", "16000"]

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-map",
        map_target,
        *codec_args,
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800, shell=False)
    if proc.returncode != 0 or not output_path.is_file():
        raise MediaProcessingError(f"Không thể trích xuất audio từ video: {proc.stderr[-500:]}")
    return output_path


def detect_silences(
    audio_path: Path,
    noise_db: str = "-35dB",
    min_silence_duration: float = 0.45,
) -> List[Tuple[float, float]]:
    ffmpeg = _require_ffmpeg()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(audio_path),
        "-af",
        f"silencedetect=noise={noise_db}:d={min_silence_duration}",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600, shell=False)
    stderr = proc.stderr or ""
    silences: List[Tuple[float, float]] = []
    pending_start: Optional[float] = None
    for line in stderr.splitlines():
        m_start = _SILENCE_START_RE.search(line)
        if m_start:
            pending_start = float(m_start.group(1))
            continue
        m_end = _SILENCE_END_RE.search(line)
        if m_end and pending_start is not None:
            silences.append((pending_start, float(m_end.group(1))))
            pending_start = None
    return silences


def split_audio_chunk(
    audio_path: Path,
    start_seconds: float,
    end_seconds: float,
    output_path: Path,
) -> Path:
    ffmpeg = _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.2, end_seconds - start_seconds)
    ext = output_path.suffix.lower()
    if ext == ".mp3":
        codec_args = ["-c:a", "libmp3lame", "-b:a", "64k", "-ac", "1", "-ar", "16000"]
    else:
        codec_args = ["-c:a", "pcm_s16le", "-ac", "1", "-ar", "16000"]

    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{start_seconds:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(audio_path),
        *codec_args,
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300, shell=False)
    if proc.returncode != 0 or not output_path.is_file():
        raise MediaProcessingError(f"Không thể cắt chunk audio [{start_seconds:.2f}-{end_seconds:.2f}]: {proc.stderr[-400:]}")
    return output_path


def _run_ffmpeg_with_progress(
    cmd: List[str],
    *,
    cwd: Optional[Path] = None,
    output_path: Path,
    total_duration: Optional[float] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """Run an FFmpeg command with live progress reporting and safe cancellation."""
    if cancel_event and cancel_event.is_set():
        raise ExportCancelledError("Đã hủy xuất video theo yêu cầu.")

    creationflags = 0x00004000 | 0x08000000 if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd.resolve()) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
        shell=False,
    )

    stop_watch = threading.Event()

    def _watch_cancel() -> None:
        while not stop_watch.is_set():
            if cancel_event and cancel_event.is_set():
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                break
            stop_watch.wait(0.25)

    watcher = threading.Thread(target=_watch_cancel, daemon=True) if cancel_event else None
    if watcher:
        watcher.start()

    tail_lines: deque[str] = deque(maxlen=80)
    try:
        if proc.stdout:
            for line in proc.stdout:
                if cancel_event and cancel_event.is_set():
                    break
                tail_lines.append(line.rstrip())
                if progress_cb and total_duration and total_duration > 0:
                    m = _FFMPEG_TIME_RE.search(line)
                    if m:
                        cur_sec = int(m.group(1)) / 1_000_000.0
                        pct = min(99.0, max(0.0, (cur_sec / total_duration) * 100.0))
                        progress_cb(pct)
        proc.wait(timeout=7200)
    finally:
        stop_watch.set()
        if watcher:
            watcher.join(timeout=1.5)

    if cancel_event and cancel_event.is_set():
        output_path.unlink(missing_ok=True)
        raise ExportCancelledError("Đã hủy xuất video theo yêu cầu.")

    return "\n".join(tail_lines) if proc.returncode != 0 or not output_path.is_file() else ""


def burn_in_subtitles(
    video_path: Path,
    subtitle_path: Path,
    output_path: Path,
    resolution: str = "original",
    crf: int = 20,
    preset: str = "fast",
    total_duration: Optional[float] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    container_format: Optional[str] = None,
    custom_audio_path: Optional[Path] = None,
    audio_mode: str = "original",
) -> Path:
    """Burn-in subtitles into target container (MP4/MKV/MOV/AVI/WebM) with smart codec & audio handling."""
    ffmpeg = _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_fmt = (container_format or output_path.suffix.lstrip(".") or "mp4").lower()

    # Probe source audio codec so we copy untouched whenever compatible with target container
    src_audio_codec = ""
    src_has_audio = False
    try:
        src_probe = probe_media(video_path, verify_subtitle_content=False)
        src_has_audio = src_probe.has_audio
        if src_probe.audio_tracks:
            src_audio_codec = (src_probe.audio_tracks[0].codec or "").lower()
    except Exception:
        src_audio_codec = ""

    # Escape filename cleanly by running FFmpeg with cwd=subtitle_path.parent
    sub_name = subtitle_path.name.replace("'", r"\'")
    scale_map = {
        "2160p": "scale=-2:2160:flags=lanczos",
        "1440p": "scale=-2:1440:flags=lanczos",
        "1080p": "scale=-2:1080:flags=lanczos",
        "720p": "scale=-2:720:flags=lanczos",
        "480p": "scale=-2:480:flags=lanczos",
    }
    vf_parts: List[str] = []
    if resolution in scale_map:
        vf_parts.append(scale_map[resolution])
    vf_parts.append(f"subtitles='{sub_name}'")

    vf_filter = ",".join(vf_parts)

    use_custom_audio = bool(custom_audio_path and custom_audio_path.is_file() and audio_mode != "original")
    keep_orig_secondary = use_custom_audio and audio_mode == "dubbed_plus_original" and src_has_audio

    # Smart container-specific video/audio codec selection
    if target_fmt == "webm":
        v_args = ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(max(18, min(40, crf + 8))), "-deadline", "realtime", "-cpu-used", "4"]
        a_codec = "libopus" if use_custom_audio else ("copy" if src_audio_codec in {"opus", "vorbis"} else "libopus")
        fallback_a = "libvorbis"
        extra_flags: List[str] = []
    elif target_fmt == "avi":
        v_args = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]
        a_codec = "libmp3lame" if use_custom_audio else ("copy" if src_audio_codec in {"mp3", "ac3", "pcm_s16le", "pcm_s24le"} else "libmp3lame")
        fallback_a = "aac"
        extra_flags = []
    elif target_fmt == "mkv":
        v_args = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]
        a_codec = "aac" if use_custom_audio else ("copy" if src_audio_codec else "copy")
        fallback_a = "aac"
        extra_flags = []
    else:
        # mp4 / mov
        v_args = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p"]
        a_codec = "aac" if use_custom_audio else ("copy" if src_audio_codec in {"aac", "mp3", "ac3", "eac3", "alac", ""} else "aac")
        fallback_a = "aac"
        extra_flags = ["-movflags", "+faststart"]

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path.resolve()),
    ]
    if use_custom_audio and custom_audio_path is not None:
        cmd.extend(["-i", str(custom_audio_path.resolve())])
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
        if keep_orig_secondary:
            cmd.extend(["-map", "0:a:0"])
    else:
        cmd.extend(["-map", "0:v:0", "-map", "0:a?"])

    cmd.extend([
        "-vf",
        vf_filter,
        *v_args,
    ])
    if use_custom_audio:
        cmd.extend([
            "-c:a:0",
            a_codec,
            "-b:a:0",
            "192k",
            "-metadata:s:a:0",
            "language=vie",
            "-metadata:s:a:0",
            "title=Lồng tiếng Tiếng Việt (VietDub AI)",
            "-disposition:a:0",
            "default",
        ])
        if keep_orig_secondary:
            orig_c = "copy" if (target_fmt in {"mp4", "mov", "mkv"} and src_audio_codec in {"aac", "mp3", "ac3", "eac3"}) else a_codec
            cmd.extend([
                "-c:a:1",
                orig_c,
                "-metadata:s:a:1",
                "title=Original Audio",
                "-disposition:a:1",
                "0",
            ])
        cmd.append("-shortest")
    else:
        cmd.extend(["-c:a", a_codec])

    cmd.extend([
        *extra_flags,
        "-progress",
        "pipe:1",
        str(output_path.resolve()),
    ])

    err = _run_ffmpeg_with_progress(
        cmd,
        cwd=subtitle_path.parent,
        output_path=output_path,
        total_duration=total_duration,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    if err:
        if "Could not find tag for codec" in err or "codec not currently supported in container" in err or a_codec == "copy":
            fallback_cmd = [fallback_a if (i > 0 and cmd[i - 1] == "-c:a") else c for i, c in enumerate(cmd)]
            err2 = _run_ffmpeg_with_progress(
                fallback_cmd,
                cwd=subtitle_path.parent,
                output_path=output_path,
                total_duration=total_duration,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
            )
            if not err2 and output_path.is_file():
                if progress_cb:
                    progress_cb(100.0)
                return output_path
        output_path.unlink(missing_ok=True)
        raise MediaProcessingError(f"FFmpeg burn-in thất bại: {err[-600:]}")

    if progress_cb:
        progress_cb(100.0)
    return output_path


def mux_soft_subtitles(
    video_path: Path,
    subtitle_path: Path,
    output_path: Path,
    container_format: str = "mp4",
    language: str = "vie",
    track_title: str = "Tiếng Việt (VietDub AI)",
    total_duration: Optional[float] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    secondary_subtitle: Optional[Dict[str, Any]] = None,
    custom_audio_path: Optional[Path] = None,
    audio_mode: str = "original",
) -> Path:
    """
    Package toggleable soft subtitle track(s) into MP4/MOV (mov_text), MKV (srt/ass), or WebM (webvtt)
    using stream-copy for compatible video/audio streams, optionally combining with Local TTS dubbed audio.
    """
    ffmpeg = _require_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = container_format.lower()
    if fmt == "avi":
        raise MediaProcessingError("Định dạng AVI không hỗ trợ track phụ đề rời; hãy chọn Burn-in hoặc MKV/MP4.")
    if fmt in {"mp4", "mov"}:
        sub_codec = "mov_text"
    elif fmt == "webm":
        sub_codec = "webvtt"
    else:
        sub_codec = "ass" if subtitle_path.suffix.lower() in {".ass", ".ssa"} else "srt"

    has_sec = bool(secondary_subtitle and secondary_subtitle.get("path") and Path(secondary_subtitle["path"]).is_file())
    use_custom_audio = bool(custom_audio_path and custom_audio_path.is_file() and audio_mode != "original")

    src_has_audio = False
    src_audio_codec = ""
    if use_custom_audio:
        try:
            sp = probe_media(video_path, verify_subtitle_content=False)
            src_has_audio = sp.has_audio
            if sp.audio_tracks:
                src_audio_codec = (sp.audio_tracks[0].codec or "").lower()
        except Exception:
            pass

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path.resolve()),
        "-i",
        str(subtitle_path.resolve()),
    ]
    next_in_idx = 2
    if has_sec:
        cmd.extend(["-i", str(Path(secondary_subtitle["path"]).resolve())])
        sec_idx = next_in_idx
        next_in_idx += 1
    else:
        sec_idx = None

    if use_custom_audio and custom_audio_path is not None:
        cmd.extend(["-i", str(custom_audio_path.resolve())])
        dub_idx = next_in_idx
    else:
        dub_idx = None

    cmd.extend(["-map", "0:v:0"])
    if use_custom_audio and dub_idx is not None:
        cmd.extend(["-map", f"{dub_idx}:a:0"])
        if audio_mode == "dubbed_plus_original" and src_has_audio:
            cmd.extend(["-map", "0:a:0"])
    else:
        cmd.extend(["-map", "0:a?"])

    cmd.extend(["-map", "1:0"])
    if sec_idx is not None:
        cmd.extend(["-map", f"{sec_idx}:0"])

    cmd.extend(["-c:v", "copy"])
    if use_custom_audio:
        a_enc = "libopus" if fmt == "webm" else "aac"
        cmd.extend([
            "-c:a:0",
            a_enc,
            "-b:a:0",
            "192k",
            "-metadata:s:a:0",
            "language=vie",
            "-metadata:s:a:0",
            "title=Lồng tiếng Tiếng Việt (VietDub AI)",
            "-disposition:a:0",
            "default",
        ])
        if audio_mode == "dubbed_plus_original" and src_has_audio:
            a1_c = "copy" if (fmt != "webm" and src_audio_codec in {"aac", "mp3", "ac3", "eac3"}) else a_enc
            cmd.extend([
                "-c:a:1",
                a1_c,
                "-metadata:s:a:1",
                "title=Original Audio",
                "-disposition:a:1",
                "0",
            ])
        cmd.append("-shortest")
    else:
        cmd.extend(["-c:a", "copy"])

    cmd.extend([
        "-c:s",
        sub_codec,
        "-metadata:s:s:0",
        f"language={language}",
        "-metadata:s:s:0",
        f"title={track_title}",
        "-metadata:s:s:0",
        f"handler_name={track_title}",
        "-disposition:s:0",
        "default",
    ])
    if has_sec:
        sec_lang = str(secondary_subtitle.get("language") or "und")
        sec_title = str(secondary_subtitle.get("title") or "Original Subtitles (Hidden — VietDub AI)")
        cmd.extend([
            "-metadata:s:s:1",
            f"language={sec_lang}",
            "-metadata:s:s:1",
            f"title={sec_title}",
            "-metadata:s:s:1",
            f"handler_name={sec_title}",
            "-disposition:s:1",
            "0",
        ])
    if fmt in {"mp4", "mov"}:
        cmd.extend(["-movflags", "+faststart"])
    cmd.extend(["-progress", "pipe:1", str(output_path.resolve())])

    err = _run_ffmpeg_with_progress(
        cmd,
        output_path=output_path,
        total_duration=total_duration,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    if err:
        output_path.unlink(missing_ok=True)
        raise MediaProcessingError(f"Đóng gói phụ đề rời (soft subtitle) thất bại: {err[-600:]}")

    if progress_cb:
        progress_cb(100.0)
    return output_path


def verify_exported_video(
    source_video_path: Path,
    output_path: Path,
    export_mode: str,
) -> Dict[str, Any]:
    """Verify exported video integrity, original audio preservation, and soft subtitle track."""
    if not output_path.is_file():
        raise MediaProcessingError("File đầu ra không tồn tại sau khi xuất.")
    size_bytes = output_path.stat().st_size
    if size_bytes <= 0:
        raise MediaProcessingError("File đầu ra rỗng (0 bytes).")

    src_probe = probe_media(source_video_path)
    out_probe = probe_media(output_path)

    if not out_probe.video_codec:
        raise MediaProcessingError("File đầu ra thiếu video stream hợp lệ.")
    if out_probe.duration_seconds <= 0:
        raise MediaProcessingError("File đầu ra có thời lượng bằng 0.")

    audio_preserved = (not src_probe.has_audio) or out_probe.has_audio
    if src_probe.has_audio and not out_probe.has_audio:
        raise MediaProcessingError("File đầu ra bị mất track âm thanh gốc.")

    soft_sub_verified = True
    if export_mode == "soft":
        soft_sub_verified = len(out_probe.subtitle_tracks) >= 1
        if not soft_sub_verified:
            raise MediaProcessingError("Không tìm thấy track phụ đề rời trong file đầu ra.")

    warnings: List[str] = []
    if src_probe.duration_seconds > 0:
        diff = abs(out_probe.duration_seconds - src_probe.duration_seconds)
        if diff > max(2.0, src_probe.duration_seconds * 0.05):
            warnings.append(
                f"Thời lượng đầu ra ({out_probe.duration_seconds:.1f}s) chênh lệch với gốc ({src_probe.duration_seconds:.1f}s)."
            )

    return {
        "ok": True,
        "container_format": out_probe.container_format,
        "file_size_bytes": size_bytes,
        "duration_seconds": out_probe.duration_seconds,
        "width": out_probe.width,
        "height": out_probe.height,
        "fps": out_probe.fps,
        "video_codec": out_probe.video_codec,
        "has_audio": out_probe.has_audio,
        "audio_preserved": audio_preserved,
        "audio_codecs": [t.codec for t in out_probe.audio_tracks],
        "soft_subtitle_verified": soft_sub_verified,
        "subtitle_tracks": [t.__dict__ for t in out_probe.subtitle_tracks],
        "warnings": warnings,
    }
