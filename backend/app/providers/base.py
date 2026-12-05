from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


class ProviderError(RuntimeError):
    """Base exception for AI provider errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "provider_error",
        retryable: bool = False,
        status_code: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.status_code = status_code


@dataclass
class TranscriptSegmentInput:
    start_seconds: float
    end_seconds: float
    text: str
    speaker_id: Optional[str] = None
    confidence: Optional[float] = None


@dataclass
class TranscriptionResult:
    segments: List[TranscriptSegmentInput]
    detected_language: Optional[str] = None
    model_used: str = ""
    raw_metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class TranslationSegmentRequest:
    segment_id: str
    segment_index: int
    start_seconds: float
    end_seconds: float
    original_text: str
    speaker_id: Optional[str] = None


@dataclass
class TranslationContext:
    source_language: str = "auto"
    target_language: str = "vi"
    translation_style: str = "natural"
    context_summary: str = ""
    glossary: List[Dict[str, str]] = field(default_factory=list)
    characters: List[Dict[str, str]] = field(default_factory=list)
    previous_segments: List[Dict[str, str]] = field(default_factory=list)
    following_segments: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class TranslatedSegmentOutput:
    segment_id: str
    translated_text: str
    confidence: Optional[float] = None


@dataclass
class TranslationResult:
    translations: List[TranslatedSegmentOutput]
    model_used: str = ""


@dataclass
class ReviewSegmentItem:
    segment_id: str
    segment_index: int
    start_seconds: float
    end_seconds: float
    original_text: str
    translated_text: str
    speaker_id: Optional[str] = None


@dataclass
class ReviewFinding:
    segment_id: str
    issue_type: str  # missing_content | mistranslation | terminology | speaker_consistency | unnatural | timing_flag
    severity: str  # info | warning | error
    note: str
    suggested_translation: Optional[str] = None


@dataclass
class QualityReviewResult:
    findings: List[ReviewFinding]
    provider_name: str
    model_used: str
    raw_summary: str = ""


@dataclass
class ProviderTestResult:
    ok: bool
    provider: str
    status: str
    message: str
    details: Dict[str, object] = field(default_factory=dict)


class TranscriptionProvider(ABC):
    name: str = "base"

    @abstractmethod
    def transcribe_audio(
        self,
        audio_path: Path,
        *,
        source_language: str = "auto",
        custom_vocabulary: Optional[List[str]] = None,
        enable_diarization: bool = True,
    ) -> TranscriptionResult:
        """Transcribe an audio chunk and return timestamped segments."""


class TranslationProvider(ABC):
    name: str = "base"

    @abstractmethod
    def translate_segments(
        self,
        segments: List[TranslationSegmentRequest],
        context: TranslationContext,
    ) -> TranslationResult:
        """Translate subtitle segments into target language while preserving segment IDs and timestamps."""


class QualityReviewProvider(ABC):
    name: str = "base"

    @abstractmethod
    def review_translations(
        self,
        segments: List[ReviewSegmentItem],
        context: TranslationContext,
        high_quality: bool = False,
    ) -> QualityReviewResult:
        """Review translated segments for omissions, mistranslations, terminology, and naturalness."""
