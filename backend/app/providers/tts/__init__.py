"""Local TTS provider package."""
from __future__ import annotations

from typing import Dict

from app.providers.tts.audio_result import (
    TTSAudioResult,
    TTSEngineInfo,
    TTSEngineStatus,
    TTSErrorInfo,
    TTSVoiceProfile,
)
from app.providers.tts.base import LocalTTSProviderError, TTSProvider
from app.providers.tts.vieneu_provider import VieNeuTTSProvider

_PROVIDERS: Dict[str, TTSProvider] = {
    "vieneu": VieNeuTTSProvider(),
}

DEFAULT_LOCAL_TTS_ENGINE = "vieneu"
DEFAULT_LOCAL_TTS_PRECISION = "int8"


def get_tts_provider(engine_id: str) -> TTSProvider:
    key = (engine_id or DEFAULT_LOCAL_TTS_ENGINE).strip().lower()
    provider = _PROVIDERS.get(key)
    if provider is None:
        raise LocalTTSProviderError(
            f"Local TTS engine '{engine_id}' không hợp lệ hoặc không được hỗ trợ.",
            code="unknown_engine",
            retryable=False,
        )
    return provider


def list_tts_providers() -> list[TTSProvider]:
    return [_PROVIDERS["vieneu"]]


__all__ = [
    "DEFAULT_LOCAL_TTS_ENGINE",
    "DEFAULT_LOCAL_TTS_PRECISION",
    "LocalTTSProviderError",
    "TTSAudioResult",
    "TTSEngineInfo",
    "TTSEngineStatus",
    "TTSErrorInfo",
    "TTSProvider",
    "TTSVoiceProfile",
    "VieNeuTTSProvider",
    "get_tts_provider",
    "list_tts_providers",
]
