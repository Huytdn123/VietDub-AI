"""Abstract Local TTS provider contract."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.providers.tts.audio_result import (
    TTSAudioResult,
    TTSEngineInfo,
    TTSEngineStatus,
    TTSVoiceProfile,
)


class LocalTTSProviderError(RuntimeError):
    """Raised when a local TTS engine cannot initialize, clone, or synthesize."""

    def __init__(self, message: str, *, code: str = "tts_error", retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class TTSProvider(ABC):
    """Unified Local TTS interface isolating engine specifics from dubbing services."""

    engine_id: str = "base"

    @abstractmethod
    def get_model_info(self) -> TTSEngineInfo:
        """Return static engine capabilities, license, sample rate, and defaults."""

    @abstractmethod
    def get_engine_status(self) -> TTSEngineStatus:
        """Return installation, cache, load, and worker execution status."""

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Verify Python environment, packages, and CPU worker readiness."""

    @abstractmethod
    def list_voices(self) -> List[TTSVoiceProfile]:
        """List preset voices shipped with or currently loaded by the engine."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        voice_id: Optional[str] = None,
        reference_audio_path: Optional[Path] = None,
        language: str = "vi",
        speed: float = 1.0,
        style: Optional[str] = None,
        precision: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> TTSAudioResult:
        """Synthesize Vietnamese speech into a WAV file at output_path."""

    @abstractmethod
    def clone_voice(
        self,
        reference_audio_path: Path,
        display_name: str,
        *,
        voice_id: Optional[str] = None,
        project_id: Optional[str] = None,
        latent_output_path: Optional[Path] = None,
        denoise: bool = True,
    ) -> TTSVoiceProfile:
        """Enroll or validate a local cloned voice from reference audio."""

    def cancel(self, task_id: Optional[str] = None) -> bool:
        """Cancel an in-flight synthesis task when supported by the worker."""
        return False
