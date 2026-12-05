from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes as wintypes
import os
import re
from pathlib import Path
from typing import Optional

from app.config import get_settings

KEYRING_SERVICE = "VietDubAI"
GEMINI_KEY_USERNAME = "gemini_api_key"
_SECRET_KEY_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(?i)(api[_-]?key|x-goog-api-key|authorization)\s*[:=]\s*['\"]?([A-Za-z0-9\-_.]{12,})['\"]?"),
]


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_protect(plaintext: bytes) -> bytes:
    if os.name != "nt":
        raise RuntimeError("DPAPI is only available on Windows")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob = _DataBlob(len(plaintext), ctypes.create_string_buffer(plaintext, len(plaintext)))
    out_blob = _DataBlob()
    if not crypt32.CryptProtectData(
        ctypes.byref(in_blob), "VietDubAI", None, None, None, 0, ctypes.byref(out_blob)
    ):
        raise RuntimeError("Windows DPAPI CryptProtectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(ciphertext: bytes) -> bytes:
    if os.name != "nt":
        raise RuntimeError("DPAPI is only available on Windows")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob = _DataBlob(len(ciphertext), ctypes.create_string_buffer(ciphertext, len(ciphertext)))
    out_blob = _DataBlob()
    if not crypt32.CryptUnprotectData(
        ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)
    ):
        raise RuntimeError("Windows DPAPI CryptUnprotectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_secret_file() -> Path:
    settings = get_settings()
    settings.ensure_storage_dirs()
    return settings.resolved_storage_dir / ".gemini_key.dpapi"


def mask_secret(secret: Optional[str]) -> Optional[str]:
    if not secret:
        return None
    cleaned = secret.strip()
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}{'*' * 8}{cleaned[-4:]}"


def store_gemini_api_key(api_key: str) -> str:
    cleaned = api_key.strip()
    if not cleaned:
        raise ValueError("API key cannot be empty")

    # 1. Try Windows Credential Manager via keyring first
    try:
        import keyring

        keyring.set_password(KEYRING_SERVICE, GEMINI_KEY_USERNAME, cleaned)
        # Remove legacy fallback file if present
        dpapi_file = _dpapi_secret_file()
        if dpapi_file.exists():
            dpapi_file.unlink()
        return "windows_credential_manager"
    except Exception:
        pass

    # 2. Fallback to Windows DPAPI encrypted blob (never plaintext, never SQLite)
    if os.name == "nt":
        encrypted = _dpapi_protect(cleaned.encode("utf-8"))
        dpapi_file = _dpapi_secret_file()
        dpapi_file.write_text(base64.b64encode(encrypted).decode("ascii"), encoding="ascii")
        return "windows_dpapi"

    raise RuntimeError("No secure credential storage backend available")


def get_gemini_api_key() -> Optional[str]:
    # 1. Check keyring first
    try:
        import keyring

        secret = keyring.get_password(KEYRING_SERVICE, GEMINI_KEY_USERNAME)
        if secret:
            return secret.strip()
    except Exception:
        pass

    # 2. Check Windows DPAPI file
    dpapi_file = _dpapi_secret_file()
    if os.name == "nt" and dpapi_file.is_file():
        try:
            raw = base64.b64decode(dpapi_file.read_text(encoding="ascii"))
            return _dpapi_unprotect(raw).decode("utf-8").strip()
        except Exception:
            pass

    # 3. Optional environment override (not persisted in SQLite)
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    return env_key or None


def delete_gemini_api_key() -> None:
    try:
        import keyring

        keyring.delete_password(KEYRING_SERVICE, GEMINI_KEY_USERNAME)
    except Exception:
        pass

    dpapi_file = _dpapi_secret_file()
    if dpapi_file.is_file():
        dpapi_file.unlink()


def get_gemini_key_status() -> dict:
    key = get_gemini_api_key()
    if not key:
        return {"configured": False, "masked_key": None, "storage_backend": None}

    backend = "environment"
    try:
        import keyring

        if keyring.get_password(KEYRING_SERVICE, GEMINI_KEY_USERNAME):
            backend = "windows_credential_manager"
    except Exception:
        pass

    if backend == "environment" and _dpapi_secret_file().is_file():
        backend = "windows_dpapi"

    return {
        "configured": True,
        "masked_key": mask_secret(key),
        "storage_backend": backend,
    }


def redact_secrets(text: str) -> str:
    if not text:
        return text
    redacted = text
    current_key = get_gemini_api_key()
    if current_key and len(current_key) >= 8:
        redacted = redacted.replace(current_key, mask_secret(current_key) or "[REDACTED]")

    for pattern in _SECRET_KEY_PATTERNS:
        redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted
