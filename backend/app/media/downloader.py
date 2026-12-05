from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

from app.config import get_ffmpeg_path
from app.schemas import UrlFormatOption, UrlInspectResponse
from app.security.validators import ValidationError, sanitize_filename, validate_external_url


class DownloadError(RuntimeError):
    """Raised when inspecting or downloading a video URL fails."""


def _human_format_note(fmt: dict) -> str:
    parts = []
    if fmt.get("format_note"):
        parts.append(str(fmt["format_note"]))
    if fmt.get("fps"):
        parts.append(f"{fmt['fps']}fps")
    if fmt.get("vcodec") and fmt.get("vcodec") != "none":
        parts.append(str(fmt["vcodec"]).split(".")[0])
    if fmt.get("acodec") and fmt.get("acodec") != "none":
        parts.append(str(fmt["acodec"]).split(".")[0])
    return " · ".join(parts)


def inspect_video_url(url: str) -> UrlInspectResponse:
    safe_url = validate_external_url(url, resolve_dns=True)

    try:
        import yt_dlp
    except ImportError as exc:
        raise DownloadError("Thư viện yt-dlp chưa được cài đặt.") from exc

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 20,
        "extract_flat": False,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(safe_url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        msg = str(exc)
        if "DRM" in msg.upper() or "WIDEVINE" in msg.upper():
            raise DownloadError("Video được bảo vệ bởi DRM. VietDub AI không hỗ trợ vượt DRM.") from exc
        raise DownloadError(f"Không thể lấy thông tin từ URL: {msg}") from exc
    except Exception as exc:
        raise DownloadError(f"Lỗi khi kiểm tra URL: {exc}") from exc

    if not isinstance(info, dict):
        raise DownloadError("URL không trả về metadata video hợp lệ.")

    if info.get("is_live"):
        raise DownloadError("Không hỗ trợ livestream trực tiếp chưa kết thúc.")

    raw_formats = info.get("formats") or []
    options: List[UrlFormatOption] = []
    seen_ids = set()

    for fmt in reversed(raw_formats):
        fmt_id = str(fmt.get("format_id") or "")
        ext = str(fmt.get("ext") or "mp4")
        vcodec = fmt.get("vcodec")
        acodec = fmt.get("acodec")
        if not fmt_id or fmt_id in seen_ids:
            continue
        if vcodec == "none":
            continue
        seen_ids.add(fmt_id)
        width = fmt.get("width")
        height = fmt.get("height")
        resolution = f"{width}x{height}" if width and height else ("Audio only" if vcodec == "none" else fmt.get("resolution"))
        size = fmt.get("filesize") or fmt.get("filesize_approx")
        options.append(
            UrlFormatOption(
                format_id=fmt_id,
                ext=ext,
                resolution=resolution,
                filesize_bytes=int(size) if size else None,
                vcodec=vcodec,
                acodec=acodec,
                note=_human_format_note(fmt),
            )
        )
        if len(options) >= 12:
            break

    sub_dict = info.get("subtitles") or {}
    sub_langs = sorted(list(sub_dict.keys()))

    est_size = info.get("filesize") or info.get("filesize_approx")
    if not est_size and options:
        est_size = options[0].filesize_bytes

    return UrlInspectResponse(
        url=safe_url,
        title=str(info.get("title") or "Video không tiêu đề"),
        uploader=info.get("uploader") or info.get("channel"),
        duration_seconds=float(info["duration"]) if info.get("duration") else None,
        thumbnail=info.get("thumbnail"),
        extractor=info.get("extractor_key") or info.get("extractor"),
        estimated_size_bytes=int(est_size) if est_size else None,
        has_subtitles=len(sub_langs) > 0,
        subtitle_languages=sub_langs,
        formats=options,
    )


def _resolve_download_format(format_id: Optional[str]) -> str:
    fmt = (format_id or "").strip()
    if not fmt or fmt.lower() in {"auto", "best", "bestvideo+bestaudio/best"}:
        return "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best"
    if "+" in fmt or "/" in fmt:
        return fmt
    # If user picked a video-only DASH format (e.g. 137/248/399), ensure yt-dlp merges best audio.
    return f"{fmt}[acodec!=none]/{fmt}+bestaudio[ext=m4a]/{fmt}+bestaudio/bestvideo+bestaudio/best"


def download_video_url(
    url: str,
    dest_dir: Path,
    format_id: Optional[str] = None,
    max_filesize_mb: int = 4096,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Path:
    safe_url = validate_external_url(url, resolve_dns=True)
    dest_dir.mkdir(parents=True, exist_ok=True)

    try:
        import yt_dlp
    except ImportError as exc:
        raise DownloadError("Thư viện yt-dlp chưa được cài đặt.") from exc

    selected_fmt = _resolve_download_format(format_id)
    max_bytes = max_filesize_mb * 1024 * 1024
    downloaded_paths: List[Path] = []

    def _hook(d: dict) -> None:
        status = d.get("status")
        if status == "downloading" and progress_cb:
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            pct = (done / total * 100.0) if total > 0 else 0.0
            progress_cb(min(99.0, pct), f"Đang tải video ({pct:.1f}%)")
        elif status == "finished":
            fn = d.get("filename")
            if fn:
                downloaded_paths.append(Path(fn))

    out_template = str(dest_dir / "%(title).80s_%(id)s.%(ext)s")
    ydl_opts = {
        "format": selected_fmt,
        "outtmpl": out_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "max_filesize": max_bytes,
        "merge_output_format": "mp4",
        "ffmpeg_location": str(get_ffmpeg_path()),
        "socket_timeout": 30,
        "progress_hooks": [_hook],
        "restrictfilenames": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(safe_url, download=True)
            prepared = Path(ydl.prepare_filename(info))
    except yt_dlp.utils.DownloadError as exc:
        msg = str(exc)
        if "DRM" in msg.upper():
            raise DownloadError("Video được bảo vệ bởi DRM và không thể tải.") from exc
        raise DownloadError(f"Tải video từ URL thất bại: {msg}") from exc
    except ValidationError:
        raise
    except Exception as exc:
        raise DownloadError(f"Lỗi khi tải video: {exc}") from exc

    # Locate final merged file
    candidate = prepared
    if not candidate.is_file():
        mp4_candidate = prepared.with_suffix(".mp4")
        if mp4_candidate.is_file():
            candidate = mp4_candidate
        elif downloaded_paths and downloaded_paths[-1].is_file():
            candidate = downloaded_paths[-1]
        else:
            files = sorted(dest_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
            if not files:
                raise DownloadError("Tải hoàn tất nhưng không tìm thấy file video đầu ra.")
            candidate = files[0]

    # Rename safely inside dest_dir
    clean_name = sanitize_filename(candidate.name, fallback="downloaded_video.mp4")
    final_path = dest_dir / clean_name
    if candidate != final_path:
        candidate.replace(final_path)

    if final_path.stat().st_size > max_bytes:
        final_path.unlink(missing_ok=True)
        raise DownloadError(f"Dung lượng file tải về vượt giới hạn {max_filesize_mb} MB.")

    if progress_cb:
        progress_cb(100.0, "Đã tải video thành công")
    return final_path
