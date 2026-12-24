from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


ProviderMode = Literal["gemini_only", "gemini_high_quality"]
TranslationStyle = Literal[
    "natural",
    "formal",
    "casual",
    "documentary",
    "movie_tv",
    "technical",
    "educational",
]
SubtitleMode = Literal["auto", "extract_track", "ocr_burned_in", "ocr_plus_asr", "transcribe_audio"]
ExportFormat = Literal["srt", "vtt", "ass", "mp4", "mkv"]
ExportContentMode = Literal["vietnamese", "original", "bilingual"]
SuggestionIssueType = Literal[
    "mistranslation",
    "omission",
    "grammar",
    "terminology",
    "unnatural_translation",
    "subtitle_too_long",
    "timing_issue",
]
SuggestionStatus = Literal["pending", "accepted", "rejected", "manually_edited"]


OcrMode = Literal["fast", "balanced", "accurate"]


class OcrRoiBox(BaseModel):
    x: float = Field(ge=0.0, le=0.95)
    y: float = Field(ge=0.0, le=0.95)
    w: float = Field(ge=0.05, le=1.0)
    h: float = Field(ge=0.05, le=1.0)


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=2000)
    source_type: Literal["local", "url"] = "local"
    source_url: Optional[str] = Field(default=None, max_length=2048)
    source_language: str = Field(default="auto", max_length=32)
    target_language: str = Field(default="vi", max_length=32)
    provider_mode: ProviderMode = "gemini_only"
    translation_style: TranslationStyle = "natural"
    subtitle_mode: SubtitleMode = "auto"
    context_summary: Optional[str] = Field(default=None, max_length=4000)
    characters: List[Dict[str, str]] = Field(default_factory=list)


class ProjectUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=255)
    description: Optional[str] = Field(default=None, max_length=2000)
    source_language: Optional[str] = Field(default=None, max_length=32)
    target_language: Optional[str] = Field(default=None, max_length=32)
    provider_mode: Optional[ProviderMode] = None
    translation_style: Optional[TranslationStyle] = None
    subtitle_mode: Optional[SubtitleMode] = None
    context_summary: Optional[str] = Field(default=None, max_length=4000)
    characters: Optional[List[Dict[str, str]]] = None


class MediaTrackAudio(BaseModel):
    index: int
    codec: Optional[str] = None
    language: Optional[str] = None
    title: Optional[str] = None
    channels: Optional[int] = None
    sample_rate: Optional[int] = None


class MediaTrackSubtitle(BaseModel):
    index: int
    codec: Optional[str] = None
    language: Optional[str] = None
    title: Optional[str] = None
    is_text_based: bool = True
    is_default: bool = False
    is_forced: bool = False
    has_content: bool = True
    cue_count: Optional[int] = None
    sample_text: Optional[str] = None


class MediaFileOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    original_filename: str
    mime_type: str
    file_size_bytes: int
    duration_seconds: float
    width: Optional[int] = None
    height: Optional[int] = None
    fps: Optional[float] = None
    video_codec: Optional[str] = None
    source_format: str = "mp4"
    audio_tracks: List[MediaTrackAudio] = Field(default_factory=list)
    subtitle_tracks: List[MediaTrackSubtitle] = Field(default_factory=list)
    detected_case: str
    has_audio: bool
    has_embedded_subtitles: bool
    has_valid_subtitle_track: bool = False
    has_burned_in_subtitles: bool = False
    burned_in_sample_texts: List[str] = Field(default_factory=list)
    subtitle_source_summary: str = ""
    ocr_status: str = "not_run"
    ocr_confidence_level: str = "none"
    ocr_avg_confidence: float = 0.0
    ocr_progress_percent: float = 0.0
    ocr_status_message: str = ""
    ocr_segment_count: int = 0
    ocr_mode: str = "balanced"
    ocr_roi_box: Optional[Dict[str, Any]] = None
    ocr_roi_boxes: List[Dict[str, Any]] = Field(default_factory=list)
    ocr_frames_checked: int = 0
    ocr_frames_with_text: int = 0
    ocr_frames_empty: int = 0
    ocr_elapsed_seconds: float = 0.0
    ocr_processed_seconds: float = 0.0
    ocr_speed_fps: float = 0.0
    ocr_eta_seconds: float = 0.0
    ocr_ram_mb: float = 0.0
    ocr_cpu_percent: float = 0.0
    ocr_current_interval_seconds: float = 0.5
    ocr_coverage_ratio: float = 0.0
    ocr_missing_intervals: List[Dict[str, Any]] = Field(default_factory=list)
    ocr_uncertain_gaps: bool = False
    ocr_debug_report: Optional[Dict[str, Any]] = None
    recommended_subtitle_mode: str = "auto"
    created_at: datetime


class OcrExtractRequest(BaseModel):
    ocr_engine: Literal["auto", "rapidocr"] = "auto"
    ocr_mode: Optional[OcrMode] = None
    sample_fps: Optional[float] = Field(default=None, ge=0.2, le=5.0)
    sample_interval_seconds: Optional[float] = Field(default=None, ge=0.2, le=5.0)
    roi_bottom_ratio: Optional[float] = Field(default=None, ge=0.10, le=0.60)
    roi_box: Optional[OcrRoiBox] = None
    roi_boxes: Optional[List[OcrRoiBox]] = None
    auto_detect_region: bool = True
    force_rescan: bool = False
    sync: bool = False


class UrlInspectRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2048)


class UrlFormatOption(BaseModel):
    format_id: str
    ext: str
    resolution: Optional[str] = None
    filesize_bytes: Optional[int] = None
    vcodec: Optional[str] = None
    acodec: Optional[str] = None
    note: Optional[str] = None


class UrlInspectResponse(BaseModel):
    url: str
    title: str
    uploader: Optional[str] = None
    duration_seconds: Optional[float] = None
    thumbnail: Optional[str] = None
    extractor: Optional[str] = None
    estimated_size_bytes: Optional[int] = None
    has_subtitles: bool = False
    subtitle_languages: List[str] = Field(default_factory=list)
    formats: List[UrlFormatOption] = Field(default_factory=list)


class UrlDownloadConfirmRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
    format_id: Optional[str] = Field(default="bestvideo+bestaudio/best", max_length=128)


class StartJobRequest(BaseModel):
    subtitle_mode: Optional[SubtitleMode] = None
    provider_mode: Optional[ProviderMode] = None
    translation_style: Optional[TranslationStyle] = None
    source_language: Optional[str] = Field(default=None, max_length=32)
    target_language: Optional[str] = Field(default=None, max_length=32)
    selected_audio_stream: Optional[int] = None
    selected_subtitle_stream: Optional[int] = None
    chunk_duration_seconds: Optional[int] = Field(default=None, ge=30, le=3600)
    overlap_seconds: Optional[int] = Field(default=None, ge=0, le=60)
    enable_ocr_fallback: bool = False
    ocr_engine: Literal["auto", "rapidocr"] = "auto"
    confirm_full_asr_fallback: bool = False
    custom_vocabulary: List[str] = Field(default_factory=list)
    translate_enabled: bool = True


class RetranslateRequest(BaseModel):
    model: Optional[str] = Field(default=None, max_length=128)
    translation_style: Optional[TranslationStyle] = None
    scope: Literal["all", "untranslated_or_flagged", "selected"] = "all"
    selected_segment_ids: List[str] = Field(default_factory=list)
    preserve_manual_edits: bool = False
    save_model_as_default: bool = False
    track_id: Optional[str] = None


class JobChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    chunk_index: int
    start_seconds: float
    end_seconds: float
    overlap_start_seconds: float
    overlap_end_seconds: float
    status: str
    retry_count: int
    error_message: Optional[str] = None


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    state: str
    subtitle_mode: str
    provider_mode: str
    translation_style: str
    source_language: str
    target_language: str
    detected_language: Optional[str] = None
    selected_audio_stream: Optional[int] = None
    selected_subtitle_stream: Optional[int] = None
    chunk_duration_seconds: int
    overlap_seconds: int
    progress_percent: float
    current_step_message: str
    total_chunks: int
    completed_chunks: int
    failed_chunks: int
    error_message: Optional[str] = None
    checkpoint_data: Dict[str, Any] = Field(default_factory=dict)
    chunks: List[JobChunkOut] = Field(default_factory=list)
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


class GlossaryItemCreate(BaseModel):
    source_term: str = Field(min_length=1, max_length=255)
    target_term: str = Field(min_length=1, max_length=255)
    category: Literal["character", "term", "place", "style_note"] = "term"
    notes: Optional[str] = Field(default=None, max_length=500)


class GlossaryItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    source_term: str
    target_term: str
    category: str
    notes: Optional[str] = None
    created_at: datetime


class SubtitleSegmentCreate(BaseModel):
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(gt=0.0)
    original_text: str = Field(default="", max_length=4000)
    translated_text: str = Field(default="", max_length=4000)
    speaker_id: Optional[str] = Field(default=None, max_length=64)

    @field_validator("end_seconds")
    @classmethod
    def check_end_after_start(cls, v: float, info) -> float:
        start = info.data.get("start_seconds", 0.0)
        if v <= start:
            raise ValueError("end_seconds phải lớn hơn start_seconds")
        return v


class SubtitleSegmentUpdate(BaseModel):
    start_seconds: Optional[float] = Field(default=None, ge=0.0)
    end_seconds: Optional[float] = Field(default=None, gt=0.0)
    original_text: Optional[str] = Field(default=None, max_length=4000)
    translated_text: Optional[str] = Field(default=None, max_length=4000)
    speaker_id: Optional[str] = Field(default=None, max_length=64)
    review_status: Optional[Literal["pending", "ok", "warning", "edited", "accepted", "skipped_ad", "skipped_credit"]] = None
    review_note: Optional[str] = Field(default=None, max_length=1000)
    region_id: Optional[str] = Field(default=None, max_length=48)
    bbox: Optional[Dict[str, float]] = None
    style_override: Optional[Dict[str, Any]] = None


class SubtitleSplitRequest(BaseModel):
    split_time_seconds: Optional[float] = Field(default=None, ge=0.0)
    original_split_index: Optional[int] = Field(default=None, ge=0)
    translated_split_index: Optional[int] = Field(default=None, ge=0)


class SubtitleMergeRequest(BaseModel):
    next_segment_id: str


class SubtitleBulkUpdateItem(BaseModel):
    id: str
    start_seconds: Optional[float] = Field(default=None, ge=0.0)
    end_seconds: Optional[float] = Field(default=None, gt=0.0)
    original_text: Optional[str] = None
    translated_text: Optional[str] = None
    speaker_id: Optional[str] = None
    review_status: Optional[str] = None


class SubtitleBulkRequest(BaseModel):
    action: Literal["update_many", "search_replace", "shift_time", "clear_translations", "delete_all"]
    items: List[SubtitleBulkUpdateItem] = Field(default_factory=list)
    search_text: Optional[str] = None
    replace_text: Optional[str] = None
    field_target: Literal["original_text", "translated_text", "both"] = "translated_text"
    case_sensitive: bool = False
    shift_seconds: Optional[float] = None
    segment_ids: List[str] = Field(default_factory=list)


class SubtitleSegmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    track_id: str
    segment_index: int
    start_seconds: float
    end_seconds: float
    original_text: str
    translated_text: str
    speaker_id: Optional[str] = None
    confidence: Optional[float] = None
    review_status: str
    review_note: Optional[str] = None
    validation_issues: List[str] = Field(default_factory=list)
    region_id: str = "default"
    bbox: Optional[Dict[str, float]] = None
    style_override: Optional[Dict[str, Any]] = None
    updated_at: datetime


class SubtitleTrackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    name: str
    source_kind: str
    language: str
    stream_index: Optional[int] = None
    is_active: bool
    style_config: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class AssStyleConfig(BaseModel):
    preset: str = Field(default="classic_white", max_length=32)
    font_name: str = Field(default="Arial", max_length=64)
    font_size: int = Field(default=40, ge=10, le=96)
    bold: bool = False
    italic: bool = False
    primary_color: str = Field(default="&H00FFFFFF", max_length=16)
    secondary_color: str = Field(default="&H0000FFFF", max_length=16)
    outline_color: str = Field(default="&H00000000", max_length=16)
    back_color: str = Field(default="&H80000000", max_length=16)
    background_enabled: bool = False
    bg_opacity: float = Field(default=0.78, ge=0.0, le=1.0)
    bg_radius: int = Field(default=8, ge=0, le=32)
    bg_padding_x: int = Field(default=12, ge=0, le=48)
    bg_padding_y: int = Field(default=6, ge=0, le=32)
    bilingual_separate_bg: bool = True
    secondary_text_color: str = Field(default="&H00E8D8D0", max_length=16)
    secondary_back_color: str = Field(default="&H99000000", max_length=16)
    secondary_bg_opacity: float = Field(default=0.72, ge=0.0, le=1.0)
    border_style: int = Field(default=1, ge=1, le=3)
    outline: float = Field(default=2.0, ge=0.0, le=10.0)
    shadow: float = Field(default=1.0, ge=0.0, le=10.0)
    alignment: int = Field(default=2, ge=1, le=9)
    margin_v: int = Field(default=28, ge=0, le=300)
    margin_l: int = Field(default=20, ge=0, le=300)
    margin_r: int = Field(default=20, ge=0, le=300)
    line_spacing: float = Field(default=1.25, ge=0.8, le=2.5)
    max_width_percent: int = Field(default=92, ge=35, le=100)
    bilingual_order: Literal["translated_first", "original_first"] = "translated_first"
    pos_x: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    pos_y: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    mask_enabled: bool = False
    mask_auto_layout: bool = True
    mask_auto_size: bool = True
    mask_fixed_width_pct: Optional[int] = Field(default=None, ge=20, le=100)
    mask_fixed_height_px: Optional[int] = Field(default=None, ge=24, le=400)
    mask_max_width_pct: int = Field(default=94, ge=40, le=100)
    mask_max_height_pct: int = Field(default=38, ge=10, le=70)
    mask_min_font_size: int = Field(default=22, ge=10, le=32)
    manual_font_size: Optional[bool] = None


class ExportRequest(BaseModel):
    format: ExportFormat
    content_mode: ExportContentMode = "vietnamese"
    bilingual_order: Literal["translated_first", "original_first"] = "translated_first"
    track_id: Optional[str] = None
    ass_style: AssStyleConfig = Field(default_factory=AssStyleConfig)
    mp4_resolution: Literal["original", "1080p", "720p", "480p"] = "original"
    mp4_crf: int = Field(default=20, ge=14, le=32)
    mp4_preset: Literal["ultrafast", "veryfast", "fast", "medium", "slow"] = "fast"
    confirm_overwrite: bool = False


class ExportResponse(BaseModel):
    export_id: str
    filename: str
    format: str
    content_mode: str
    file_size_bytes: int
    download_url: str


class SubtitleSuggestionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    track_id: str
    segment_id: str
    segment_index: Optional[int] = None
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    source_provider: str
    issue_type: str
    severity: str
    reason: str
    original_text_snapshot: str
    current_translation_snapshot: str
    suggested_translation: Optional[str] = None
    action_kind: str
    proposed_splits: List[Dict[str, Any]] = Field(default_factory=list)
    proposed_start_seconds: Optional[float] = None
    proposed_end_seconds: Optional[float] = None
    status: str
    resolved_text: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class SuggestionManualEditRequest(BaseModel):
    translated_text: str = Field(max_length=4000)
    original_text: Optional[str] = Field(default=None, max_length=4000)


class SuggestionBatchRequest(BaseModel):
    action: Literal["accept_all", "reject_all", "accept_selected", "reject_selected"]
    suggestion_ids: List[str] = Field(default_factory=list)


class SmartLengthScanRequest(BaseModel):
    use_ai_shorten: bool = False
    track_id: Optional[str] = None


class SubtitleChangeHistoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    track_id: str
    segment_id: Optional[str] = None
    suggestion_id: Optional[str] = None
    action: str
    summary: str
    is_undone: bool
    created_at: datetime


class ExportQaItem(BaseModel):
    segment_id: str
    segment_index: int
    severity: Literal["error", "warning"]
    category: str
    message: str


class ExportQaReportOut(BaseModel):
    can_export_cleanly: bool
    has_critical_errors: bool
    pending_suggestions_count: int
    critical_errors_count: int
    warnings_count: int
    missing_translation_count: int
    too_long_count: int
    timestamp_issue_count: int
    items: List[ExportQaItem] = Field(default_factory=list)


class ExportVideoRequest(BaseModel):
    format: Literal["auto", "mp4", "mkv", "mov", "avi", "webm"] = "auto"
    export_mode: Literal["burn_in", "soft"] = "burn_in"
    content_mode: ExportContentMode = "vietnamese"
    audio_mode: Literal["original", "dubbed_only", "dubbed_plus_original"] = "original"
    bilingual_order: Literal["translated_first", "original_first"] = "translated_first"
    track_id: Optional[str] = None
    output_filename: Optional[str] = Field(default=None, max_length=180)
    output_dir: Optional[str] = Field(default=None, max_length=512)
    ass_style: AssStyleConfig = Field(default_factory=AssStyleConfig)
    resolution: Literal["original", "2160p", "1440p", "1080p", "720p", "480p"] = "original"
    quality: Literal["original", "high", "balanced", "compact"] = "original"
    crf: int = Field(default=18, ge=14, le=32)
    preset: Literal["ultrafast", "veryfast", "fast", "medium", "slow"] = "fast"
    acknowledge_warnings: bool = False


class ExportJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    track_id: str
    format: str
    export_mode: str
    content_mode: str
    output_filename: str
    output_dir: str
    output_path: str
    state: str
    progress_percent: float
    status_message: str
    error_message: Optional[str] = None
    output_file_size_bytes: Optional[int] = None
    integrity_report: Dict[str, Any] = Field(default_factory=dict)
    download_url: Optional[str] = None
    created_at: datetime
    finished_at: Optional[datetime] = None
    updated_at: datetime


class ProjectSummaryOut(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    source_type: str
    source_url: Optional[str] = None
    source_language: str
    target_language: str
    provider_mode: str
    translation_style: str
    subtitle_mode: str
    status: str
    context_summary: Optional[str] = None
    characters: List[Dict[str, str]] = Field(default_factory=list)
    subtitle_style: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    media: Optional[MediaFileOut] = None
    latest_job: Optional[JobOut] = None
    segment_count: int = 0
    pending_review_count: int = 0


class ProviderSettingsUpdate(BaseModel):
    gemini_api_key: Optional[str] = Field(default=None, max_length=512)
    clear_gemini_api_key: bool = False
    gemini_transcription_model: Optional[str] = Field(default=None, max_length=128)
    gemini_translation_model: Optional[str] = Field(default=None, max_length=128)
    gemini_review_model: Optional[str] = Field(default=None, max_length=128)
    default_provider_mode: Optional[ProviderMode] = None


class LocalTtsSettingsUpdate(BaseModel):
    default_engine: Optional[Literal["vieneu"]] = None
    precision: Optional[Literal["int8", "fp32"]] = None
    resource_profile: Optional[Literal["eco", "balanced", "performance"]] = None
    cpu_threads: Optional[int] = Field(default=None, ge=1, le=16)
    concurrency: Optional[int] = Field(default=None, ge=1, le=2)
    ram_pause_threshold_mb: Optional[int] = Field(default=None, ge=512, le=8192)
    pause_during_heavy_export: Optional[bool] = None
    max_auto_speed: Optional[float] = Field(default=None, ge=1.0, le=1.5)
    models_cache_dir: Optional[str] = Field(default=None, max_length=512)


class GeneralSettingsUpdate(BaseModel):
    chunk_duration_seconds: Optional[int] = Field(default=None, ge=60, le=3600)
    overlap_seconds: Optional[int] = Field(default=None, ge=0, le=60)
    max_concurrent_jobs: Optional[int] = Field(default=None, ge=1, le=3)
    max_chunk_workers: Optional[int] = Field(default=None, ge=1, le=4)
    max_upload_mb: Optional[int] = Field(default=None, ge=100, le=20480)
    default_translation_style: Optional[TranslationStyle] = None
    ocr_mode: Optional[OcrMode] = None
    ocr_fps: Optional[float] = Field(default=None, ge=0.2, le=5.0)
    ocr_sample_interval_seconds: Optional[float] = Field(default=None, ge=0.2, le=5.0)
    max_concurrent_ocr_jobs: Optional[int] = Field(default=None, ge=1, le=2)
    ocr_roi_bottom_ratio: Optional[float] = Field(default=None, ge=0.1, le=0.6)
    subtitle_max_lines: Optional[int] = Field(default=None, ge=1, le=4)
    subtitle_max_chars_per_line: Optional[int] = Field(default=None, ge=24, le=120)
    subtitle_target_cps_min: Optional[float] = Field(default=None, ge=10.0, le=25.0)
    subtitle_target_cps_max: Optional[float] = Field(default=None, ge=14.0, le=35.0)
    subtitle_min_duration: Optional[float] = Field(default=None, ge=0.4, le=3.0)
    subtitle_max_duration: Optional[float] = Field(default=None, ge=3.0, le=15.0)
    keyboard_shortcuts_enabled: Optional[bool] = None
    keyboard_shortcuts: Optional[Dict[str, str]] = None
    ass_style: Optional[AssStyleConfig] = None
    local_tts: Optional[LocalTtsSettingsUpdate] = None


class GeminiTestRequest(BaseModel):
    api_key: Optional[str] = Field(default=None, max_length=512)
    model: Optional[str] = Field(default=None, max_length=128)


class ProcessingLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: Optional[str] = None
    job_id: Optional[str] = None
    stage: str
    level: str
    message: str
    created_at: datetime
