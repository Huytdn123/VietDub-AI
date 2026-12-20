from __future__ import annotations

import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

from pydantic import BaseModel, Field

from app.pipeline.context_manager import CORE_TRANSLATION_PRINCIPLE, TRANSLATION_STYLE_DESCRIPTIONS
from app.providers.base import (
    ProviderError,
    ProviderTestResult,
    QualityReviewProvider,
    QualityReviewResult,
    ReviewFinding,
    ReviewSegmentItem,
    TranscriptSegmentInput,
    TranscriptionProvider,
    TranscriptionResult,
    TranslatedSegmentOutput,
    TranslationContext,
    TranslationProvider,
    TranslationResult,
    TranslationSegmentRequest,
)
from app.security.secrets import get_gemini_api_key, redact_secrets

T = TypeVar("T")
logger = logging.getLogger(__name__)

CURATED_GEMINI_MODELS = [
    {
        "id": "gemini-3.5-transcribe",
        "label": "Gemini 3.5 Transcribe (Speech-to-Text)",
        "roles": ["transcription"],
        "notes": "Chuyên nhận diện giọng nói, timestamps và phân tách người nói.",
    },
    {
        "id": "gemini-4-helium",
        "label": "Gemini 4 Helium (Mặc định)",
        "roles": ["transcription", "translation"],
        "notes": "Khuyên dùng: dịch mượt, giữ dấu câu và định dạng sạch.",
    },
    {
        "id": "gemini-3.5-flash",
        "label": "Gemini 3.5 Flash",
        "roles": ["transcription", "translation"],
        "notes": "Hiểu ngữ cảnh và xưng hô tốt, giữ dấu câu chuẩn.",
    },
    {
        "id": "gemini-3.6-flash",
        "label": "Gemini 3.6 Flash",
        "roles": ["transcription", "translation"],
        "notes": "Cân bằng tốc độ và độ tự nhiên của lời thoại.",
    },
    {
        "id": "gemini-3.8-flash",
        "label": "Gemini 3.8 Flash",
        "roles": ["transcription", "translation"],
        "notes": "Văn phong thoại tự nhiên, phản hồi chậm hơn.",
    },
    {
        "id": "gemini-4-hydrogen",
        "label": "Gemini 4 Hydrogen",
        "roles": ["transcription", "translation"],
        "notes": "Chất lượng cao, đôi khi quá tải giờ cao điểm.",
    },
    {
        "id": "gemini-3.1-flash-lite",
        "label": "Gemini 3.1 Flash-Lite",
        "roles": ["transcription", "translation"],
        "notes": "Nhanh, giữ xưng hô và định dạng ổn định.",
    },
    {
        "id": "gemini-2.5-flash",
        "label": "Gemini 2.5 Flash",
        "roles": ["transcription", "translation"],
        "notes": "Rất nhanh, phù hợp làm dự phòng tốc độ cao.",
    },
    {
        "id": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash-Lite",
        "roles": ["transcription", "translation"],
        "notes": "Rất nhanh, tiết kiệm cho phụ đề dài.",
    },
    {
        "id": "gemma-4-26b-a4b-it",
        "label": "Gemma 4 26B A4B IT",
        "roles": ["translation"],
        "notes": "Model mở, dự phòng cuối khi Gemini lỗi.",
    },
]

TRANSLATION_MODEL_FALLBACK_ORDER: List[str] = [
    str(m["id"])
    for m in CURATED_GEMINI_MODELS
    if "translation" in (m.get("roles") or [])
]


def get_translation_fallback_chain(primary_model: str) -> List[str]:
    """Return sequential model fallback chain starting from selected model downward."""
    chosen = (primary_model or "gemini-4-helium").strip() or "gemini-4-helium"
    if chosen in TRANSLATION_MODEL_FALLBACK_ORDER:
        idx = TRANSLATION_MODEL_FALLBACK_ORDER.index(chosen)
        return list(TRANSLATION_MODEL_FALLBACK_ORDER[idx:])
    return [chosen, *TRANSLATION_MODEL_FALLBACK_ORDER]


_NON_FALLBACK_ERROR_CODES = {"missing_api_key", "sdk_missing", "auth_error", "quota_exceeded"}


def capitalize_sentence_start(text: str) -> str:
    """Capitalize the first letter of a translated subtitle cue (and dialogue lines after '- ')
    and strip trailing commas (',' / '，') at the end of a cue while preserving mid-sentence commas.
    """
    if not text:
        return text
    lines = text.split("\n")
    out_lines: List[str] = []
    for idx, line in enumerate(lines):
        if idx == 0:
            chars = list(line)
            start_pos = 0
            stripped_l = line.lstrip()
            if stripped_l.startswith("["):
                close_idx = line.find("]")
                if close_idx != -1:
                    start_pos = close_idx + 1
            for i in range(start_pos, len(chars)):
                ch = chars[i]
                if ch.isalpha():
                    if ch.islower():
                        chars[i] = ch.upper()
                    break
            out_lines.append("".join(chars))
        else:
            stripped = line.lstrip()
            if stripped and stripped[0] in ("-", "–", "—"):
                chars = list(line)
                after_dash = False
                for i, ch in enumerate(chars):
                    if not after_dash and ch in ("-", "–", "—"):
                        after_dash = True
                        continue
                    if after_dash and ch.isalpha():
                        if ch.islower():
                            chars[i] = ch.upper()
                        break
                out_lines.append("".join(chars))
            else:
                out_lines.append(line)
    # Remove trailing commas at the very end of the subtitle cue (keep commas inside the sentence)
    if out_lines:
        out_lines[-1] = re.sub(r"[,，]+\s*$", "", out_lines[-1]).rstrip()
    return "\n".join(out_lines)


def _run_with_model_fallback(
    primary_model: str,
    call_for_model: Callable[[str], T],
    *,
    auto_fallback: bool = True,
) -> tuple[T, str]:
    """Run Gemini operation and step down sequentially to fallback models on per-model errors."""
    chosen = (primary_model or "gemini-4-helium").strip() or "gemini-4-helium"
    chain = get_translation_fallback_chain(chosen) if auto_fallback else [chosen]
    last_err: Optional[ProviderError] = None
    for idx, candidate_model in enumerate(chain):
        has_next = idx < len(chain) - 1
        try:
            if not has_next:
                res = _with_backoff(lambda m=candidate_model: call_for_model(m), max_attempts=4, base_delay=2.0)
                return res, candidate_model
            try:
                return call_for_model(candidate_model), candidate_model
            except Exception as first_exc:
                mapped = _classify_gemini_exception(first_exc)
                if mapped.code in _NON_FALLBACK_ERROR_CODES:
                    raise mapped from first_exc
                if mapped.code == "transient_error" and mapped.status_code not in (503, 502, 500):
                    time.sleep(1.0)
                    return call_for_model(candidate_model), candidate_model
                raise mapped from first_exc
        except Exception as exc:
            mapped = _classify_gemini_exception(exc)
            last_err = mapped
            if mapped.code in _NON_FALLBACK_ERROR_CODES or not has_next:
                raise mapped from exc
            logger.warning(
                "Gemini model %s failed (%s); falling back to %s",
                candidate_model,
                mapped.code,
                chain[idx + 1],
            )
    assert last_err is not None
    raise last_err


class _StructuredTranscriptCue(BaseModel):
    start_seconds: float = Field(description="Timestamp bắt đầu (giây, tính từ đầu đoạn audio này)")
    end_seconds: float = Field(description="Timestamp kết thúc (giây, tính từ đầu đoạn audio này)")
    text: str = Field(description="Nguyên văn lời thoại trong đoạn audio")
    speaker_id: Optional[str] = Field(default=None, description="Nhãn người nói nếu phân biệt được, ví dụ Speaker 1")


class _StructuredTranscriptResponse(BaseModel):
    detected_language: Optional[str] = Field(default=None, description="Mã ngôn ngữ chính phát hiện được, ví dụ en, ja, zh")
    segments: List[_StructuredTranscriptCue] = Field(default_factory=list)


class _StructuredTranslationItem(BaseModel):
    segment_id: str
    translated_text: str


class _StructuredTranslationResponse(BaseModel):
    translations: List[_StructuredTranslationItem] = Field(default_factory=list)


class _StructuredReviewFinding(BaseModel):
    segment_id: str
    issue_type: str = Field(
        description="Một trong: mistranslation, omission, grammar, terminology, unnatural_translation, subtitle_too_long, timing_issue"
    )
    severity: str = Field(description="info, warning, hoặc error")
    note: str = Field(description="Giải thích lý do đề xuất bằng tiếng Việt")
    suggested_translation: Optional[str] = Field(default=None)


_ISSUE_TYPE_ALIASES = {
    "missing_content": "omission",
    "unnatural": "unnatural_translation",
    "timing_flag": "timing_issue",
    "speaker_consistency": "terminology",
}


def normalize_issue_type(raw: str) -> str:
    cleaned = (raw or "unnatural_translation").strip().lower()
    mapped = _ISSUE_TYPE_ALIASES.get(cleaned, cleaned)
    valid = {
        "mistranslation",
        "omission",
        "grammar",
        "terminology",
        "unnatural_translation",
        "subtitle_too_long",
        "timing_issue",
    }
    return mapped if mapped in valid else "unnatural_translation"


class _StructuredReviewResponse(BaseModel):
    summary: str
    findings: List[_StructuredReviewFinding] = Field(default_factory=list)


def _parse_duration_offset(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    val = str(raw).strip().lower()
    if val.endswith("s"):
        val = val[:-1]
    try:
        return float(val)
    except ValueError:
        m = re.match(r"(?:(\d+)m)?([0-9.]+)", val)
        if m:
            mins = float(m.group(1) or 0)
            secs = float(m.group(2))
            return mins * 60.0 + secs
    return None


def _build_client(api_key: Optional[str] = None, api_version: Optional[str] = None):
    key = (api_key or get_gemini_api_key() or "").strip()
    if not key:
        raise ProviderError(
            "Chưa cấu hình Gemini API key. Vui lòng nhập API key trong mục Nhà cung cấp AI.",
            code="missing_api_key",
            retryable=False,
        )
    try:
        from google import genai
    except ImportError as exc:
        raise ProviderError("Thư viện google-genai chưa được cài đặt.", code="sdk_missing", retryable=False) from exc

    kwargs: Dict[str, Any] = {"api_key": key}
    if api_version:
        kwargs["http_options"] = {"api_version": api_version}
    return genai.Client(**kwargs)


def _classify_gemini_exception(exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    msg = redact_secrets(str(exc))
    lower = msg.lower()
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

    if status_code == 429 or "resource_exhausted" in lower or "quota" in lower or "rate limit" in lower:
        return ProviderError(
            f"Gemini API vượt giới hạn quota/tần suất (429): {msg}",
            code="quota_exceeded",
            retryable=False,
            status_code=429,
        )
    if status_code in (401, 403) or "api_key_invalid" in lower or "invalid api key" in lower or "permission_denied" in lower:
        return ProviderError(
            f"Gemini API key không hợp lệ hoặc bị từ chối quyền: {msg}",
            code="auth_error",
            retryable=False,
            status_code=int(status_code) if isinstance(status_code, int) else 401,
        )
    if status_code == 404 or "not found" in lower:
        return ProviderError(
            f"Model hoặc endpoint Gemini không tồn tại/không khả dụng: {msg}",
            code="model_not_found",
            retryable=False,
            status_code=404,
        )
    if any(tok in lower for tok in ("timeout", "timed out", "deadline_exceeded", "503", "502", "500", "unavailable", "connection")):
        return ProviderError(
            f"Lỗi kết nối/tạm thời từ Gemini API: {msg}",
            code="transient_error",
            retryable=True,
            status_code=int(status_code) if isinstance(status_code, int) else 503,
        )
    return ProviderError(f"Lỗi Gemini API: {msg}", code="gemini_error", retryable=False)


def _with_backoff(fn: Callable[[], T], max_attempts: int = 4, base_delay: float = 2.0) -> T:
    last_err: Optional[ProviderError] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            mapped = _classify_gemini_exception(exc)
            last_err = mapped
            if not mapped.retryable or attempt >= max_attempts:
                raise mapped from exc
            sleep_s = base_delay * (2 ** (attempt - 1)) + random.uniform(0.1, 0.8)
            time.sleep(min(sleep_s, 30.0))
    assert last_err is not None
    raise last_err


def _group_words_into_subtitle_segments(
    words: List[Dict[str, Any]],
    fallback_text: str,
) -> List[TranscriptSegmentInput]:
    if not words:
        cleaned = fallback_text.strip()
        if not cleaned:
            return []
        return [TranscriptSegmentInput(start_seconds=0.0, end_seconds=5.0, text=cleaned)]

    segments: List[TranscriptSegmentInput] = []
    cur_words: List[str] = []
    cur_start: Optional[float] = None
    cur_end: float = 0.0
    cur_speaker: Optional[str] = None

    def _flush() -> None:
        nonlocal cur_words, cur_start, cur_end, cur_speaker
        if cur_words and cur_start is not None:
            joined = " ".join(cur_words).replace(" ,", ",").replace(" .", ".").replace(" !", "!").replace(" ?", "?").strip()
            if joined:
                segments.append(
                    TranscriptSegmentInput(
                        start_seconds=round(max(0.0, cur_start), 3),
                        end_seconds=round(max(cur_start + 0.35, cur_end), 3),
                        text=joined,
                        speaker_id=cur_speaker,
                    )
                )
        cur_words = []
        cur_start = None
        cur_speaker = None

    for w in words:
        token = str(w.get("text") or "").strip()
        if not token:
            continue
        w_start = w.get("start")
        w_end = w.get("end")
        speaker = w.get("speaker")
        if w_start is None:
            w_start = cur_end
        if w_end is None:
            w_end = float(w_start) + 0.3

        if cur_start is None:
            cur_start = float(w_start)
            cur_end = float(w_end)
            cur_speaker = speaker
            cur_words.append(token)
            continue

        pause = float(w_start) - cur_end
        speaker_changed = speaker is not None and cur_speaker is not None and speaker != cur_speaker
        projected_len = sum(len(x) + 1 for x in cur_words) + len(token)
        elapsed = float(w_end) - cur_start
        prev_ended_sentence = bool(cur_words and cur_words[-1][-1:] in ".!?。！？")

        if speaker_changed or pause >= 0.75 or (prev_ended_sentence and (projected_len >= 28 or elapsed >= 2.2)) or projected_len >= 84 or elapsed >= 6.5:
            _flush()
            cur_start = float(w_start)
            cur_speaker = speaker

        cur_words.append(token)
        cur_end = max(cur_end, float(w_end))

    _flush()
    return segments


def _extract_interaction_words_and_text(interaction: Any) -> tuple[List[Dict[str, Any]], str]:
    full_text = (getattr(interaction, "output_text", None) or "").strip()
    words: List[Dict[str, Any]] = []
    text_parts: List[str] = []

    steps = getattr(interaction, "steps", None) or []
    for step in steps:
        contents = getattr(step, "content", None) or []
        for item in contents:
            txt = getattr(item, "text", None)
            if txt:
                text_parts.append(txt)
            annotations = getattr(item, "annotations", None) or []
            for ann in annotations:
                ann_type = getattr(ann, "type", "")
                if ann_type == "word_info" or (hasattr(ann, "start_offset") and hasattr(ann, "text")):
                    w_txt = getattr(ann, "text", None)
                    if not w_txt and txt and getattr(ann, "start_index", None) is not None and getattr(ann, "end_index", None) is not None:
                        w_txt = txt[ann.start_index : ann.end_index]
                    words.append(
                        {
                            "text": w_txt or "",
                            "start": _parse_duration_offset(getattr(ann, "start_offset", None)),
                            "end": _parse_duration_offset(getattr(ann, "end_offset", None)),
                            "speaker": getattr(ann, "speaker", None),
                        }
                    )

    if not full_text and text_parts:
        full_text = "\n".join(text_parts).strip()
    return words, full_text


def list_available_gemini_models(api_key: Optional[str] = None) -> List[Dict[str, str]]:
    client = _build_client(api_key=api_key)
    try:
        pager = client.models.list()
        items: List[Dict[str, str]] = []
        for m in pager:
            name = getattr(m, "name", "") or ""
            short_id = name.replace("models/", "")
            if not short_id:
                continue
            display = getattr(m, "display_name", None) or short_id
            items.append({"id": short_id, "display_name": display})
        return items
    except Exception as exc:
        raise _classify_gemini_exception(exc) from exc


def test_gemini_connection(api_key: Optional[str] = None, model: str = "gemini-4-helium") -> ProviderTestResult:
    try:
        client = _build_client(api_key=api_key)
        target_model = (model or "gemini-4-helium").strip()

        def _call():
            if target_model == "gemini-3.5-transcribe":
                # Verify key via models.get / models.list because transcribe model expects audio input
                models = list(client.models.list())
                return f"Kết nối thành công ({len(models)} models khả dụng)"
            resp = client.models.generate_content(
                model=target_model,
                contents="Trả lời đúng 1 từ: OK",
            )
            return (getattr(resp, "text", None) or "OK").strip()

        preview = _with_backoff(_call, max_attempts=2, base_delay=1.0)
        return ProviderTestResult(
            ok=True,
            provider="gemini",
            status="connected",
            message=f"Kết nối Gemini API thành công với model `{target_model}`.",
            details={"model": target_model, "response_preview": preview[:80]},
        )
    except ProviderError as err:
        return ProviderTestResult(
            ok=False,
            provider="gemini",
            status=err.code,
            message=str(err),
            details={"model": model},
        )
    except Exception as exc:
        err = _classify_gemini_exception(exc)
        return ProviderTestResult(
            ok=False,
            provider="gemini",
            status=err.code,
            message=str(err),
            details={"model": model},
        )


class GeminiTranscriptionProvider(TranscriptionProvider):
    name = "gemini"

    def __init__(self, model: str = "gemini-3.5-transcribe", api_key: Optional[str] = None) -> None:
        self.model = (model or "gemini-3.5-transcribe").strip()
        self.api_key = api_key

    def _upload_and_wait(self, client: Any, audio_path: Path):
        uploaded = client.files.upload(file=str(audio_path))
        file_name = getattr(uploaded, "name", None)
        state = getattr(getattr(uploaded, "state", None), "name", None) or str(getattr(uploaded, "state", ""))
        deadline = time.time() + 180
        while state.upper() == "PROCESSING" and time.time() < deadline and file_name:
            time.sleep(2.0)
            uploaded = client.files.get(name=file_name)
            state = getattr(getattr(uploaded, "state", None), "name", None) or str(getattr(uploaded, "state", ""))
        if state.upper() == "FAILED":
            raise ProviderError("Gemini Files API xử lý file audio thất bại.", code="file_processing_failed", retryable=True)
        return uploaded

    def _transcribe_with_dedicated_model(
        self,
        client: Any,
        uploaded_file: Any,
        source_language: str,
        custom_vocabulary: Optional[List[str]],
        enable_diarization: bool,
    ) -> TranscriptionResult:
        mode_cfg: Dict[str, Any] = {
            "type": "verbatim",
            "timestamp_granularities": ["word"],
        }
        if enable_diarization:
            mode_cfg["diarization_mode"] = "speaker"

        trans_cfg: Dict[str, Any] = {"mode": mode_cfg}
        if source_language and source_language != "auto":
            trans_cfg["language_codes"] = [source_language]
        if custom_vocabulary:
            trans_cfg["custom_vocabulary"] = custom_vocabulary[:1000]

        interaction = client.interactions.create(
            model=self.model,
            api_version="v1beta",
            input=[
                {
                    "type": "audio",
                    "uri": uploaded_file.uri,
                    "mime_type": uploaded_file.mime_type or "audio/mpeg",
                }
            ],
            generation_config={"transcription_config": trans_cfg},
            timeout=600.0,
        )

        words, full_text = _extract_interaction_words_and_text(interaction)
        segments = _group_words_into_subtitle_segments(words, full_text)
        return TranscriptionResult(
            segments=segments,
            detected_language=source_language if source_language != "auto" else None,
            model_used=self.model,
            raw_metadata={"word_count": len(words), "method": "interactions_transcribe"},
        )

    def _transcribe_with_multimodal_model(
        self,
        client: Any,
        model_id: str,
        uploaded_file: Any,
        source_language: str,
        custom_vocabulary: Optional[List[str]],
        enable_diarization: bool,
    ) -> TranscriptionResult:
        from google.genai import types

        lang_hint = (
            f"Ngôn ngữ dự kiến: {source_language}."
            if source_language and source_language != "auto"
            else "Hãy tự nhận diện ngôn ngữ chính trong audio."
        )
        vocab_hint = (
            f"Từ vựng/tên riêng cần ưu tiên nhận diện chính xác: {', '.join(custom_vocabulary[:100])}."
            if custom_vocabulary
            else ""
        )
        speaker_hint = "Phân biệt người nói nếu có nhiều giọng (ví dụ Speaker 1, Speaker 2)." if enable_diarization else ""

        prompt = (
            "Bạn là hệ thống tách phụ đề chính xác tuyệt đối từ audio.\n"
            "Yêu cầu bắt buộc:\n"
            "1. Ghi lại đầy đủ 100% lời thoại hoặc lời bài hát đúng như phát ra; KHÔNG tóm tắt, KHÔNG bỏ sót câu, KHÔNG rút gọn hay gộp các cụm lặp lại (ví dụ hát/nói 3 lần 'Keep it up' phải ghi đủ cả 3 lần).\n"
            "2. Chia thành các câu/đoạn phụ đề ngắn gọn, dễ đọc (mỗi đoạn khoảng 1-6 giây).\n"
            "3. Cung cấp start_seconds và end_seconds chính xác tính bằng giây từ đầu file audio này.\n"
            f"4. {lang_hint} {speaker_hint} {vocab_hint}\n"
            "Trả về đúng JSON schema."
        )

        response = client.models.generate_content(
            model=model_id,
            contents=[uploaded_file, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_StructuredTranscriptResponse,
                temperature=0.1,
            ),
        )

        parsed = getattr(response, "parsed", None)
        if parsed is None:
            data = json.loads(response.text)
            parsed = _StructuredTranscriptResponse.model_validate(data)

        segments = [
            TranscriptSegmentInput(
                start_seconds=round(max(0.0, seg.start_seconds), 3),
                end_seconds=round(max(seg.start_seconds + 0.2, seg.end_seconds), 3),
                text=seg.text.strip(),
                speaker_id=seg.speaker_id,
            )
            for seg in parsed.segments
            if seg.text.strip()
        ]
        return TranscriptionResult(
            segments=segments,
            detected_language=parsed.detected_language,
            model_used=model_id,
            raw_metadata={"method": "multimodal_generate_content"},
        )

    def transcribe_audio(
        self,
        audio_path: Path,
        *,
        source_language: str = "auto",
        custom_vocabulary: Optional[List[str]] = None,
        enable_diarization: bool = True,
    ) -> TranscriptionResult:
        client = _build_client(api_key=self.api_key)
        uploaded_file = None
        try:
            uploaded_file = _with_backoff(lambda: self._upload_and_wait(client, audio_path), max_attempts=3)

            if "transcribe" in self.model.lower():
                try:
                    return _with_backoff(
                        lambda: self._transcribe_with_dedicated_model(
                            client, uploaded_file, source_language, custom_vocabulary, enable_diarization
                        ),
                        max_attempts=3,
                    )
                except ProviderError as err:
                    # Fallback cleanly to multimodal model only if dedicated transcribe endpoint/model isn't supported for this key
                    if err.code in {"model_not_found"}:
                        return _with_backoff(
                            lambda: self._transcribe_with_multimodal_model(
                                client,
                                "gemini-4-hydrogen",
                                uploaded_file,
                                source_language,
                                custom_vocabulary,
                                enable_diarization,
                            ),
                            max_attempts=3,
                        )
                    raise
            else:
                return _with_backoff(
                    lambda: self._transcribe_with_multimodal_model(
                        client,
                        self.model,
                        uploaded_file,
                        source_language,
                        custom_vocabulary,
                        enable_diarization,
                    ),
                    max_attempts=3,
                )
        finally:
            if uploaded_file is not None and getattr(uploaded_file, "name", None):
                try:
                    client.files.delete(name=uploaded_file.name)
                except Exception:
                    pass


class GeminiTranslationProvider(TranslationProvider):
    name = "gemini"

    def __init__(
        self,
        model: str = "gemini-4-helium",
        api_key: Optional[str] = None,
        auto_fallback: bool = True,
    ) -> None:
        self.model = (model or "gemini-4-helium").strip()
        self.api_key = api_key
        self.auto_fallback = auto_fallback

    def translate_segments(
        self,
        segments: List[TranslationSegmentRequest],
        context: TranslationContext,
    ) -> TranslationResult:
        from google.genai import types

        if not segments:
            return TranslationResult(translations=[], model_used=self.model)

        client = _build_client(api_key=self.api_key)
        style_desc = TRANSLATION_STYLE_DESCRIPTIONS.get(
            context.translation_style, TRANSLATION_STYLE_DESCRIPTIONS["natural"]
        )

        payload = {
            "source_language": context.source_language,
            "target_language": context.target_language,
            "translation_style": context.translation_style,
            "style_guidance": style_desc,
            "core_principle": CORE_TRANSLATION_PRINCIPLE,
            "video_context_summary": context.context_summary,
            "characters": context.characters,
            "glossary": context.glossary,
            "previous_context": context.previous_segments,
            "following_context_for_reference_only": context.following_segments,
            "segments_to_translate": [
                {
                    "segment_id": s.segment_id,
                    "index": s.segment_index,
                    "start_seconds": s.start_seconds,
                    "end_seconds": s.end_seconds,
                    "speaker_id": s.speaker_id,
                    "original_text": s.original_text,
                }
                for s in segments
            ],
        }

        system_instruction = (
            "Bạn là biên dịch viên phụ đề chuyên nghiệp dịch sang tiếng Việt theo phong cách Natural Contextual Translation.\n"
            "QUY TẮC BẮT BUỘC:\n"
            "1. Ưu tiên tiếng Việt tự nhiên, giàu ngữ cảnh và truyền tải đúng cảm xúc như lời người Việt thực sự nói; KHÔNG dịch word-by-word máy móc.\n"
            "2. Đọc hiểu ngữ cảnh của cả đoạn hội thoại (`video_context_summary`, `previous_context`, `following_context_for_reference_only`, `glossary`, `characters`) trước khi dịch từng câu.\n"
            "3. ĐƯỢC QUYỀN DỊCH THOÁT Ý, NHƯNG KHÔNG ĐƯỢC PHÉP THOÁT NGHĨA: có thể thay đổi cấu trúc câu, cách diễn đạt và thành ngữ cho phù hợp văn hóa Việt Nam.\n"
            "4. Có thể bổ sung từ nối, đại từ xưng hô hoặc ngữ cảnh vừa đủ để câu dễ hiểu, tự nhiên, nhưng TUYỆT ĐỐI KHÔNG tự sáng tác thông tin hay cảm xúc không có trong bản gốc.\n"
            "5. Giữ đúng ý nghĩa, thái độ, cảm xúc và mối quan hệ xưng hô nhất quán giữa các nhân vật theo `characters` và `glossary`.\n"
            "6. Nếu câu gốc ngắn gọn, bản dịch cũng phải ngắn gọn, súc tích để dễ đọc trên video.\n"
            "7. Không tự ý gộp, tách câu hoặc thay đổi timestamp; giữ nguyên chính xác từng `segment_id` và trả về đúng đủ số lượng segment.\n"
            "8. Translate the text while preserving the exact original line structure. Treat each newline as a mandatory structural boundary. Return the same number of lines in the same order. Do not merge, split, add, or remove lines. Translate content only, without reformatting the author's subtitle layout.\n"
            "9. Luôn viết hoa chữ cái đầu tiên của mỗi `translated_text` và KHÔNG đặt dấu phẩy (,) ở cuối câu phụ đề (dấu phẩy giữa câu vẫn giữ bình thường)."
        )

        def _call_model(candidate_model: str):
            resp = client.models.generate_content(
                model=candidate_model,
                contents=json.dumps(payload, ensure_ascii=False),
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=_StructuredTranslationResponse,
                    temperature=0.3,
                ),
            )
            parsed = getattr(resp, "parsed", None)
            if parsed is None:
                parsed = _StructuredTranslationResponse.model_validate_json(resp.text)
            if segments and (not parsed.translations or not any((item.translated_text or "").strip() for item in parsed.translations)):
                raise ProviderError(
                    f"Model {candidate_model} trả về kết quả dịch rỗng.",
                    code="empty_translation",
                    retryable=True,
                )
            return parsed

        parsed, active_model = _run_with_model_fallback(
            self.model,
            _call_model,
            auto_fallback=self.auto_fallback,
        )
        by_id = {item.segment_id: capitalize_sentence_start(item.translated_text.strip()) for item in parsed.translations}
        outputs = [
            TranslatedSegmentOutput(
                segment_id=s.segment_id,
                translated_text=by_id.get(s.segment_id, ""),
                confidence=None,  # Never fabricate confidence scores
            )
            for s in segments
        ]
        return TranslationResult(translations=outputs, model_used=active_model)


class GeminiQualityReviewProvider(QualityReviewProvider):
    name = "gemini"

    def __init__(self, model: str = "gemini-4-helium", api_key: Optional[str] = None) -> None:
        self.model = (model or "gemini-4-helium").strip()
        self.api_key = api_key

    def review_translations(
        self,
        segments: List[ReviewSegmentItem],
        context: TranslationContext,
        high_quality: bool = False,
    ) -> QualityReviewResult:
        from google.genai import types

        if not segments:
            return QualityReviewResult(findings=[], provider_name=self.name, model_used=self.model)

        client = _build_client(api_key=self.api_key)
        payload = {
            "translation_style": context.translation_style,
            "context_summary": context.context_summary,
            "characters": context.characters,
            "glossary": context.glossary,
            "high_quality_audit": high_quality,
            "segments": [
                {
                    "segment_id": s.segment_id,
                    "index": s.segment_index,
                    "start_seconds": s.start_seconds,
                    "end_seconds": s.end_seconds,
                    "speaker_id": s.speaker_id,
                    "original_text": s.original_text,
                    "translated_text": s.translated_text,
                }
                for s in segments
            ],
        }
        system_instruction = (
            "Bạn là chuyên gia hiệu đính phụ đề tiếng Việt.\n"
            "Hãy kiểm tra từng segment để phát hiện:\n"
            "- omission: Dịch thiếu ý hoặc bỏ sót câu.\n"
            "- mistranslation: Dịch sai nghĩa so với bản gốc hoặc ngữ cảnh.\n"
            "- grammar: Lỗi ngữ pháp, chính tả tiếng Việt.\n"
            "- terminology: Sai tên riêng, thuật ngữ hoặc xưng hô nhân vật không nhất quán.\n"
            "- unnatural_translation: Câu dịch tiếng Việt cứng, dịch máy móc word-by-word.\n"
            "- timing_issue: Thời lượng quá ngắn/dài bất hợp lý so với nội dung (CHỈ cảnh báo, KHÔNG đề xuất sửa timestamp).\n"
            "KHÔNG tạo đề xuất tách hoặc xuống dòng câu dịch (hệ thống giao diện tự động co giãn và xuống dòng theo khung hình).\n"
            "Translate the text while preserving the exact original line structure. Treat each newline as a mandatory structural boundary. Return the same number of lines in the same order. Do not merge, split, add, or remove lines. Translate content only, without reformatting the author's subtitle layout.\n"
            "Chỉ báo cáo những lỗi thực sự cần sửa; nếu câu dịch đã tốt thì không cần đưa vào findings."
        )

        def _call_model(candidate_model: str):
            resp = client.models.generate_content(
                model=candidate_model,
                contents=json.dumps(payload, ensure_ascii=False),
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=_StructuredReviewResponse,
                    temperature=0.1,
                ),
            )
            parsed = getattr(resp, "parsed", None)
            if parsed is None:
                parsed = _StructuredReviewResponse.model_validate_json(resp.text)
            return parsed

        parsed, active_model = _run_with_model_fallback(self.model, _call_model, auto_fallback=True)
        valid_ids = {s.segment_id for s in segments}
        findings = [
            ReviewFinding(
                segment_id=f.segment_id,
                issue_type=normalize_issue_type(f.issue_type),
                severity=f.severity,
                note=f.note.strip(),
                suggested_translation=f.suggested_translation.strip() if f.suggested_translation else None,
            )
            for f in parsed.findings
            if f.segment_id in valid_ids
        ]
        return QualityReviewResult(
            findings=findings,
            provider_name=self.name,
            model_used=active_model,
            raw_summary=parsed.summary,
        )


class _ShortenedSubtitleResponse(BaseModel):
    shortened_text: str
    reason: str


def gemini_shorten_subtitle(
    original_text: str,
    current_translation: str,
    *,
    max_chars_total: int,
    max_chars_per_line: int,
    max_lines: int,
    api_key: Optional[str] = None,
    model: str = "gemini-4-helium",
) -> tuple[str, str]:
    from google.genai import types

    client = _build_client(api_key=api_key)
    prompt = (
        f"Câu gốc: {original_text}\n"
        f"Bản dịch hiện tại ({len(current_translation)} ký tự): {current_translation}\n"
        f"Hãy rút gọn bản dịch tiếng Việt xuống tối đa khoảng {max_chars_total} ký tự "
        f"(tối đa {max_lines} dòng, mỗi dòng <= {max_chars_per_line} ký tự), tự nhiên như phụ đề chuyên nghiệp, "
        f"NHƯNG PHẢI bảo toàn đầy đủ ý nghĩa cốt lõi và tên riêng, KHÔNG bỏ sót thông tin quan trọng."
    )

    def _call_model(candidate_model: str):
        resp = client.models.generate_content(
            model=candidate_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_ShortenedSubtitleResponse,
                temperature=0.2,
            ),
        )
        parsed = getattr(resp, "parsed", None)
        if parsed is None:
            parsed = _ShortenedSubtitleResponse.model_validate_json(resp.text)
        return parsed

    parsed, _used = _run_with_model_fallback(model, _call_model, auto_fallback=True)
    return parsed.shortened_text.strip(), parsed.reason.strip()
