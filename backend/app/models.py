from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), default="local", nullable=False)
    source_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_language: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    target_language: Mapped[str] = mapped_column(String(32), default="vi", nullable=False)
    provider_mode: Mapped[str] = mapped_column(String(48), default="gemini_only", nullable=False)
    agy_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    translation_style: Mapped[str] = mapped_column(String(48), default="natural", nullable=False)
    subtitle_mode: Mapped[str] = mapped_column(String(48), default="auto", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="draft", nullable=False)
    context_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    characters_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    subtitle_style_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    media_files: Mapped[list["MediaFile"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    jobs: Mapped[list["Job"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    subtitle_tracks: Mapped[list["SubtitleTrack"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    glossaries: Mapped[list["TranslationGlossary"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )


class MediaFile(Base):
    __tablename__ = "media_files"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    stored_path: Mapped[str] = mapped_column(Text, nullable=False)
    mime_type: Mapped[str] = mapped_column(String(128), default="video/mp4", nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    fps: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    video_codec: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    audio_tracks_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    subtitle_tracks_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    detected_case: Mapped[str] = mapped_column(String(64), default="CASE_B_AUDIO_ONLY", nullable=False)
    has_audio: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    has_embedded_subtitles: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_burned_in_subtitles: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ocr_probe_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    extracted_audio_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    project: Mapped["Project"] = relationship(back_populates="media_files")


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    state: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False, index=True)
    subtitle_mode: Mapped[str] = mapped_column(String(48), default="auto", nullable=False)
    provider_mode: Mapped[str] = mapped_column(String(48), default="gemini_only", nullable=False)
    agy_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    translation_style: Mapped[str] = mapped_column(String(48), default="natural", nullable=False)
    source_language: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    target_language: Mapped[str] = mapped_column(String(32), default="vi", nullable=False)
    detected_language: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    selected_audio_stream: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    selected_subtitle_stream: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    chunk_duration_seconds: Mapped[int] = mapped_column(Integer, default=900, nullable=False)
    overlap_seconds: Mapped[int] = mapped_column(Integer, default=10, nullable=False)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    current_step_message: Mapped[str] = mapped_column(String(512), default="Đang chờ xử lý", nullable=False)
    total_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completed_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    checkpoint_data_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    project: Mapped["Project"] = relationship(back_populates="jobs")
    chunks: Mapped[list["JobChunk"]] = relationship(
        back_populates="job", cascade="all, delete-orphan", order_by="JobChunk.chunk_index"
    )


class JobChunk(Base):
    __tablename__ = "job_chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    job_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    end_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    overlap_start_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    overlap_end_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    audio_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    raw_transcript_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    job: Mapped["Job"] = relationship(back_populates="chunks")


class SubtitleTrack(Base):
    __tablename__ = "subtitle_tracks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32), default="transcribed", nullable=False)
    language: Mapped[str] = mapped_column(String(32), default="auto", nullable=False)
    stream_index: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    style_config_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    project: Mapped["Project"] = relationship(back_populates="subtitle_tracks")
    segments: Mapped[list["SubtitleSegment"]] = relationship(
        back_populates="track", cascade="all, delete-orphan", order_by="SubtitleSegment.segment_index"
    )


class SubtitleSegment(Base):
    __tablename__ = "subtitle_segments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subtitle_tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    end_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    original_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    translated_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    speaker_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    review_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    review_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    validation_issues_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    region_id: Mapped[str] = mapped_column(String(48), default="default", nullable=False)
    bbox_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    style_override_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    track: Mapped["SubtitleTrack"] = relationship(back_populates="segments")


class TranslationGlossary(Base):
    __tablename__ = "translation_glossaries"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_term: Mapped[str] = mapped_column(String(255), nullable=False)
    target_term: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[str] = mapped_column(String(32), default="term", nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    project: Mapped["Project"] = relationship(back_populates="glossaries")


class ProviderSetting(Base):
    __tablename__ = "provider_settings"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    category: Mapped[str] = mapped_column(String(64), default="general", nullable=False)
    value_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class ProcessingLog(Base):
    __tablename__ = "processing_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    project_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    job_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    stage: Mapped[str] = mapped_column(String(64), default="SYSTEM", nullable=False)
    level: Mapped[str] = mapped_column(String(16), default="INFO", nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)


class SubtitleSuggestion(Base):
    __tablename__ = "subtitle_suggestions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subtitle_tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    segment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subtitle_segments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_provider: Mapped[str] = mapped_column(String(32), default="gemini", nullable=False)
    issue_type: Mapped[str] = mapped_column(String(48), default="unnatural_translation", nullable=False)
    severity: Mapped[str] = mapped_column(String(16), default="warning", nullable=False)
    reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    original_text_snapshot: Mapped[str] = mapped_column(Text, default="", nullable=False)
    current_translation_snapshot: Mapped[str] = mapped_column(Text, default="", nullable=False)
    suggested_translation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    action_kind: Mapped[str] = mapped_column(String(32), default="replace_text", nullable=False)
    proposed_splits_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    proposed_start_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    proposed_end_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="pending", nullable=False, index=True)
    resolved_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class SubtitleChangeHistory(Base):
    __tablename__ = "subtitle_change_history"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("subtitle_tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    segment_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    suggestion_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    action: Mapped[str] = mapped_column(String(48), nullable=False)
    summary: Mapped[str] = mapped_column(String(512), nullable=False)
    before_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    after_snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    is_undone: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)


class ExportJob(Base):
    __tablename__ = "export_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_id: Mapped[str] = mapped_column(String(36), nullable=False)
    format: Mapped[str] = mapped_column(String(16), nullable=False)  # mp4 | mkv
    export_mode: Mapped[str] = mapped_column(String(16), nullable=False)  # burn_in | soft
    content_mode: Mapped[str] = mapped_column(String(16), default="vietnamese", nullable=False)
    output_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    output_dir: Mapped[str] = mapped_column(Text, nullable=False)
    output_path: Mapped[str] = mapped_column(Text, nullable=False)
    options_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    state: Mapped[str] = mapped_column(String(24), default="PENDING", nullable=False, index=True)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    status_message: Mapped[str] = mapped_column(String(512), default="Đang chờ xuất video", nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    output_file_size_bytes: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    integrity_report_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), default=None, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class DubbingProject(Base):
    __tablename__ = "dubbing_projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    approval_mode: Mapped[str] = mapped_column(String(32), default="approved_only", nullable=False)
    mode: Mapped[str] = mapped_column(String(32), default="single_voice", nullable=False)
    provider: Mapped[str] = mapped_column(String(32), default="vieneu", nullable=False)
    model_id: Mapped[str] = mapped_column(String(128), default="v3-turbo-int8", nullable=False)
    language_code: Mapped[str] = mapped_column(String(16), default="vi-VN", nullable=False)
    default_voice_id: Mapped[str] = mapped_column(String(64), default="Hải Đăng", nullable=False)
    default_style: Mapped[str] = mapped_column(String(32), default="neutral", nullable=False)
    default_speech_rate: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="DRAFT", nullable=False)
    mix_settings_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    separated_bg_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    separated_vocals_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    separation_mode: Mapped[str] = mapped_column(String(48), default="original_ducking", nullable=False)
    separation_quality_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mixed_audio_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mixed_single_audio_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    mixed_multi_audio_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    single_updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    multi_updated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    legacy_gemini_migrated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    speakers: Mapped[list["DubbingSpeaker"]] = relationship(
        back_populates="dubbing_project", cascade="all, delete-orphan"
    )
    segments: Mapped[list["DubbingSegment"]] = relationship(
        back_populates="dubbing_project", cascade="all, delete-orphan", order_by="DubbingSegment.segment_index"
    )
    jobs: Mapped[list["DubbingJob"]] = relationship(
        back_populates="dubbing_project", cascade="all, delete-orphan"
    )


class DubbingSpeaker(Base):
    __tablename__ = "dubbing_speakers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    speaker_uuid: Mapped[str] = mapped_column(String(36), default=new_uuid, nullable=False, index=True)
    dubbing_project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("dubbing_projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    speaker_key: Mapped[str] = mapped_column(String(64), nullable=False)
    display_name: Mapped[str] = mapped_column(String(128), nullable=False)
    provider_id: Mapped[str] = mapped_column(String(32), default="vieneu", nullable=False)
    model_id: Mapped[str] = mapped_column(String(128), default="v3-turbo-int8", nullable=False)
    voice_id: Mapped[str] = mapped_column(String(64), default="Hải Đăng", nullable=False)
    reference_audio_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    voice_inconsistency_warning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    default_style: Mapped[str] = mapped_column(String(32), default="neutral", nullable=False)
    speech_rate: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    volume: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="auto_accepted", nullable=False)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    turn_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_speech_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    embedding_cohesion: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    f0_median_hz: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pitch_band: Mapped[str] = mapped_column(String(16), default="unknown", nullable=False)
    vocal_group: Mapped[str] = mapped_column(String(24), default="uncertain", nullable=False)
    vocal_group_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_auto_detected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    merged_into_uuid: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    voice_locked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    recommended_voice_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    recommendation_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    recommendation_reason_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    recommendation_alternatives_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    acoustic_profile_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    dubbing_project: Mapped["DubbingProject"] = relationship(back_populates="speakers")


class DubbingSegment(Base):
    __tablename__ = "dubbing_segments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    dubbing_project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("dubbing_projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    subtitle_segment_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    track_id: Mapped[str] = mapped_column(String(36), nullable=False)
    region_id: Mapped[str] = mapped_column(String(48), default="default", nullable=False)
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    source_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    translated_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    review_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    start_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    speaker_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    speaker_uuid: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    voice_id: Mapped[str] = mapped_column(String(64), default="Hải Đăng", nullable=False)
    voice_override_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    diarization_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    diarization_status: Mapped[str] = mapped_column(String(24), default="unassigned", nullable=False)
    diarization_turn_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    multi_speaker_overlap: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    style: Mapped[str] = mapped_column(String(32), default="neutral", nullable=False)
    prosody_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    provider: Mapped[str] = mapped_column(String(32), default="vieneu", nullable=False)
    model_id: Mapped[str] = mapped_column(String(128), default="v3-turbo-int8", nullable=False)
    cache_key: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    audio_asset_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    synced_audio_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    audio_duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    effective_start_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    effective_end_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    playback_rate: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    volume: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    offset_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    generation_status: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False)
    sync_warning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rate_locked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    dubbing_project: Mapped["DubbingProject"] = relationship(back_populates="segments")


class DubbingJob(Base):
    __tablename__ = "dubbing_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    dubbing_project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("dubbing_projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    project_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    job_type: Mapped[str] = mapped_column(String(32), default="generate", nullable=False)
    state: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False, index=True)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    current_step_message: Mapped[str] = mapped_column(String(512), default="Đang chờ tạo giọng đọc", nullable=False)
    total_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completed_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_items: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    output_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    options_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)

    dubbing_project: Mapped["DubbingProject"] = relationship(back_populates="jobs")


class DubbingSegmentState(Base):
    """Per-mode isolated generation state & audio paths (single_voice vs multi_speaker)."""
    __tablename__ = "dubbing_segment_states"
    __table_args__ = (
        UniqueConstraint("dubbing_project_id", "subtitle_segment_id", "mode", name="uq_dub_seg_state_mode"),
        Index("ix_dub_seg_state_proj_mode", "project_id", "mode"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    dubbing_project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("dubbing_projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    project_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    dubbing_segment_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("dubbing_segments.id", ondelete="CASCADE"), nullable=False, index=True
    )
    subtitle_segment_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String(24), nullable=False, index=True)  # single_voice | multi_speaker
    voice_id: Mapped[str] = mapped_column(String(64), default="Hải Đăng", nullable=False)
    style: Mapped[str] = mapped_column(String(32), default="neutral", nullable=False)
    provider: Mapped[str] = mapped_column(String(32), default="vieneu", nullable=False)
    model_id: Mapped[str] = mapped_column(String(128), default="v3-turbo-int8", nullable=False)
    cache_key: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    audio_asset_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    synced_audio_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    audio_duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    effective_start_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    effective_end_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    playback_rate: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    volume: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    offset_ms: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    generation_status: Mapped[str] = mapped_column(String(32), default="PENDING", nullable=False)
    sync_warning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rate_locked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class TTSVoice(Base):
    __tablename__ = "tts_voices"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    voice_id: Mapped[str] = mapped_column(String(96), unique=True, nullable=False, index=True)
    provider_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    display_name: Mapped[str] = mapped_column(String(128), nullable=False)
    gender: Mapped[Optional[str]] = mapped_column(String(24), nullable=True)
    language: Mapped[str] = mapped_column(String(32), default="vi", nullable=False)
    accent: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    voice_type: Mapped[str] = mapped_column(String(24), default="CLONED", nullable=False)
    project_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    allow_global_reuse: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    reference_audio_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    clip_start_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    clip_end_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    latent_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class SpeakerSegment(Base):
    """Audio-only diarized speech turn linked by immutable speaker_uuid (NULL when ambiguous)."""
    __tablename__ = "speaker_segments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    dubbing_project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("dubbing_projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    project_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    speaker_uuid: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    speaker_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    embedding_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    rms_energy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    f0_hz: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_anchor: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_overlap: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="auto_accepted", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class SpeakerEmbedding(Base):
    """Compact float32 CAM++ speaker embedding bank entry (references original audio, no duplicate WAVs)."""
    __tablename__ = "speaker_embeddings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    dubbing_project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("dubbing_projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    speaker_uuid: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    segment_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    start_time: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    rms_energy: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    quality_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_anchor: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    embedding_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, default=192, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class SpeakerCorrection(Base):
    """Immutable UUID-keyed manual correction log with full Undo snapshots."""
    __tablename__ = "speaker_corrections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    dubbing_project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("dubbing_projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    project_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    operation_type: Mapped[str] = mapped_column(String(48), nullable=False)
    target_speaker_uuid: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    secondary_speaker_uuid: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    subtitle_segment_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    summary: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    before_snapshot_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    after_snapshot_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    is_undone: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)


class SpeakerJob(Base):
    """Tracks asynchronous audio-only speaker diarization runs with real progress."""
    __tablename__ = "speaker_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    dubbing_project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("dubbing_projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    project_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    state: Mapped[str] = mapped_column(String(24), default="PENDING", nullable=False, index=True)
    progress_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    current_step_message: Mapped[str] = mapped_column(String(512), default="Đang chờ phân tích âm thanh", nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    options_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)
