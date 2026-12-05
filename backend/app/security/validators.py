from __future__ import annotations

import ipaddress
import mimetypes
import re
import socket
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".flv", ".wmv"}
ALLOWED_SUBTITLE_EXTENSIONS = {".srt", ".vtt", ".ass", ".ssa"}
ALLOWED_VIDEO_MIME_PREFIXES = ("video/", "application/octet-stream", "application/x-matroska", "application/mp4")

_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}
_BLOCKED_HOSTNAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}


class ValidationError(ValueError):
    """Raised when user-supplied file, path, or URL fails security validation."""


def sanitize_filename(filename: str, fallback: str = "video.mp4") -> str:
    if not filename:
        return fallback
    # Strip any path separators to eliminate path traversal attempts
    base = filename.replace("\\", "/").split("/")[-1]
    # Remove control characters, URL fragment/percent chars, and illegal Windows filename chars
    cleaned = re.sub(r'[<>:"/\\|?*#%\x00-\x1f]', "_", base).strip(" .")
    if not cleaned:
        return fallback

    stem = Path(cleaned).stem
    suffix = Path(cleaned).suffix.lower()
    if stem.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"file_{cleaned}"

    if len(cleaned) > 180:
        cleaned = f"{stem[:150]}{suffix}"
    return cleaned


def resolve_safe_path(base_dir: Path, *parts: str) -> Path:
    base_resolved = base_dir.resolve()
    target = base_resolved
    for part in parts:
        if part is None:
            raise ValidationError("Invalid empty path segment")
        if "\x00" in part:
            raise ValidationError("Null byte in path")
        target = target / part

    resolved = target.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValidationError("Path traversal detected: path escapes allowed storage directory") from exc
    return resolved


def validate_video_upload(
    filename: str,
    content_type: Optional[str],
    size_bytes: Optional[int],
    max_upload_mb: int,
) -> str:
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValidationError(
            f"Định dạng file '{ext or 'không xác định'}' không được hỗ trợ. "
            f"Hỗ trợ: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}"
        )

    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        guessed, _ = mimetypes.guess_type(safe_name)
        if not any(ct.startswith(prefix) for prefix in ALLOWED_VIDEO_MIME_PREFIXES) and ct != (guessed or ""):
            raise ValidationError(f"MIME type không hợp lệ cho video: {ct}")

    max_bytes = max_upload_mb * 1024 * 1024
    if size_bytes is not None and size_bytes > max_bytes:
        raise ValidationError(
            f"Dung lượng file vượt quá giới hạn cấu hình ({max_upload_mb} MB)."
        )
    return safe_name


def validate_subtitle_upload(filename: str) -> str:
    safe_name = sanitize_filename(filename, fallback="subtitle.srt")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_SUBTITLE_EXTENSIONS:
        raise ValidationError(
            f"Định dạng phụ đề '{ext}' không được hỗ trợ. Hỗ trợ: SRT, VTT, ASS, SSA"
        )
    return safe_name


def _is_ip_forbidden(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_external_url(url: str, resolve_dns: bool = True) -> str:
    raw = (url or "").strip()
    if not raw:
        raise ValidationError("URL không được để trống.")
    if any(ch in raw for ch in ("\r", "\n", "\x00")):
        raise ValidationError("URL chứa ký tự điều khiển không hợp lệ.")

    parsed = urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValidationError("Chỉ hỗ trợ URL http:// hoặc https://.")

    if not parsed.netloc or not parsed.hostname:
        raise ValidationError("URL thiếu tên miền hợp lệ.")

    if parsed.username or parsed.password:
        raise ValidationError("URL không được chứa thông tin đăng nhập nhúng.")

    hostname = parsed.hostname.strip().lower().rstrip(".")
    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith((".local", ".internal", ".localhost")):
        raise ValidationError("Không cho phép truy cập địa chỉ nội bộ hoặc localhost (SSRF protection).")

    # Check literal IP address first (avoid catching ValidationError which subclasses ValueError)
    ip_literal: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_ip_forbidden(ip_literal):
            raise ValidationError("Không cho phép truy cập địa chỉ IP nội bộ/loopback (SSRF protection).")
        return raw

    if resolve_dns:
        try:
            addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
        except socket.gaierror as exc:
            raise ValidationError(f"Không thể phân giải tên miền '{hostname}': {exc}") from exc

        if not addr_info:
            raise ValidationError(f"Không tìm thấy địa chỉ IP cho '{hostname}'.")

        for item in addr_info:
            sockaddr = item[4]
            ip_str = sockaddr[0].split("%")[0]
            try:
                ip_obj = ipaddress.ip_address(ip_str)
            except ValueError as exc:
                raise ValidationError(f"Địa chỉ IP phân giải không hợp lệ: {ip_str}") from exc
            if _is_ip_forbidden(ip_obj):
                raise ValidationError(
                    "Tên miền phân giải về địa chỉ nội bộ/riêng tư (SSRF protection)."
                )

    return raw
