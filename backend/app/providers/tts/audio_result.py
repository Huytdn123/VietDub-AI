"""Normalized data models and results shared across all Local TTS providers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

ResourceProfile = Literal["eco", "balanced", "performance"]
WorkerState = Literal["STOPPED", "STARTING", "LOADING_MODEL", "READY", "BUSY", "PAUSED", "ERROR"]


@dataclass
class TTSErrorInfo:
    code: str
    message: str
    retryable: bool = True
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "details": dict(self.details),
        }


@dataclass
class TTSAudioResult:
    ok: bool
    audio_path: Optional[str] = None
    sample_rate: int = 48000
    channels: int = 1
    duration_seconds: float = 0.0
    provider_id: str = ""
    model_id: str = ""
    voice_id: str = ""
    generation_metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[TTSErrorInfo] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "audio_path": self.audio_path,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_seconds": self.duration_seconds,
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "voice_id": self.voice_id,
            "generation_metadata": dict(self.generation_metadata),
            "error": self.error.to_dict() if self.error else None,
        }


@dataclass
class TTSVoiceProfile:
    voice_id: str
    provider_id: str
    display_name: str
    gender: Optional[str] = None
    language: str = "vi"
    accent: Optional[str] = None
    voice_type: Literal["PRESET", "CLONED"] = "PRESET"
    reference_audio_path: Optional[str] = None
    model_version: str = ""
    description: str = ""
    featured_rank: Optional[int] = None
    style_tag: Optional[str] = None
    project_id: Optional[str] = None
    created_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "voice_id": self.voice_id,
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "gender": self.gender,
            "language": self.language,
            "accent": self.accent,
            "voice_type": self.voice_type,
            "reference_audio_path": self.reference_audio_path,
            "model_version": self.model_version,
            "description": self.description,
            "featured_rank": self.featured_rank,
            "style_tag": self.style_tag,
            "project_id": self.project_id,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }


@dataclass
class TTSEngineInfo:
    engine_id: str
    display_name: str
    model_id: str
    default_voice_id: str
    sample_rate: int
    license_spdx: str
    weights_license: str
    supports_local_wav_cloning: bool
    supports_zip_voice_import: bool
    supports_emotion_cues: bool
    supported_precisions: List[str] = field(default_factory=list)
    supported_languages: List[str] = field(default_factory=lambda: ["vi", "en"])
    description: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "display_name": self.display_name,
            "model_id": self.model_id,
            "default_voice_id": self.default_voice_id,
            "sample_rate": self.sample_rate,
            "license_spdx": self.license_spdx,
            "weights_license": self.weights_license,
            "supports_local_wav_cloning": self.supports_local_wav_cloning,
            "supports_zip_voice_import": self.supports_zip_voice_import,
            "supports_emotion_cues": self.supports_emotion_cues,
            "supported_precisions": list(self.supported_precisions),
            "supported_languages": list(self.supported_languages),
            "description": self.description,
            "notes": self.notes,
        }


@dataclass
class TTSEngineStatus:
    engine_id: str
    installed: bool
    model_cached: bool
    model_loaded: bool
    worker_state: WorkerState
    precision: str = "int8"
    cache_size_mb: float = 0.0
    error_message: Optional[str] = None
    capabilities: Optional[TTSEngineInfo] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "installed": self.installed,
            "model_cached": self.model_cached,
            "model_loaded": self.model_loaded,
            "worker_state": self.worker_state,
            "precision": self.precision,
            "cache_size_mb": self.cache_size_mb,
            "error_message": self.error_message,
            "capabilities": self.capabilities.to_dict() if self.capabilities else None,
        }
