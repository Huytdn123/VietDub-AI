from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from app.providers.base import QualityReviewProvider, TranscriptionProvider, TranslationProvider
from app.providers.gemini_provider import (
    GeminiQualityReviewProvider,
    GeminiTranscriptionProvider,
    GeminiTranslationProvider,
)
from app.services.settings_service import get_provider_config


def get_transcription_provider(db: Session, api_key: Optional[str] = None) -> TranscriptionProvider:
    cfg = get_provider_config(db)
    return GeminiTranscriptionProvider(
        model=str(cfg.get("gemini_transcription_model") or "gemini-3.5-transcribe"),
        api_key=api_key,
    )


def get_translation_provider(
    db: Session,
    api_key: Optional[str] = None,
    model_override: Optional[str] = None,
) -> TranslationProvider:
    cfg = get_provider_config(db)
    model_name = (model_override or "").strip() or str(cfg.get("gemini_translation_model") or "gemini-4-hydrogen")
    return GeminiTranslationProvider(
        model=model_name,
        api_key=api_key,
    )


def get_gemini_review_provider(db: Session, api_key: Optional[str] = None) -> QualityReviewProvider:
    cfg = get_provider_config(db)
    return GeminiQualityReviewProvider(
        model=str(cfg.get("gemini_review_model") or "gemini-4-hydrogen"),
        api_key=api_key,
    )
