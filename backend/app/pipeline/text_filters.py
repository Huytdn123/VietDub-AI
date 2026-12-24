"""Shared credit/metadata detection for subtitles, translation, validation, and dubbing."""
from __future__ import annotations

import re
from typing import Optional

CREDIT_SKIP_REASON = "Tự động bỏ qua: dòng credit cuối phim."

# Vietnamese end-credit / crew / production patterns
_VI_CREDIT_RE = re.compile(
    r"(?:"
    r"nhà sản xuất\s*[:：]|"
    r"đạo diễn\s*[,:/：]|"
    r"biên kịch\s*[,:/：]|"
    r"hậu kỳ\s*[:：]|"
    r"chỉ đạo\s+(?:đạo cụ|phục trang|hình ảnh|nghệ thuật|âm thanh|ánh sáng)|"
    r"trợ lý\s+(?:đạo cụ|phục trang|đạo diễn|ánh sáng)|"
    r"hóa trang\s*[:：]|"
    r"quay phim\s*[:：]|"
    r"dựng phim\s*[:：]|"
    r"hỗ trợ âm nhạc\s*[:：]|"
    r"tác phẩm của\b|"
    r"âm nhạc\s*[:：]"
    r")",
    re.IGNORECASE,
)
_VI_CAST_ROLE_RE = re.compile(r"\bvai\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,4}", re.UNICODE)
_VI_HOUSEHOLD_LIST_RE = re.compile(r"(?:\b[Hh]ộ\s+[A-ZÀ-Ỹ][^,\n]{2,24}[,\n]\s*){2,}", re.UNICODE)

# Chinese end-credit / crew / production patterns (matched directly on OCR source text before translation)
_ZH_CREDIT_RE = re.compile(
    r"(?:"
    r"制片人\s*[:：]|"
    r"出品人\s*[:：]|"
    r"监制\s*[:：]|"
    r"导演(?:编剧|后期)?\s*[:：]|"
    r"编剧\s*[:：]|"
    r"后期\s*[:：]|"
    r"道具指导\s*[:：]|"
    r"道具助理\s*[:：]|"
    r"服装指导\s*[:：]|"
    r"服装助理\s*[:：]|"
    r"化妆\s*[:：]|"
    r"摄影\s*[:：]|"
    r"剪辑\s*[:：]|"
    r"录音\s*[:：]|"
    r"灯光\s*[:：]|"
    r"美术\s*[:：]|"
    r"统筹\s*[:：]|"
    r"音乐支持\s*[:：]|"
    r"鸣谢\s*[:：]|"
    r"特别鸣谢\s*[:：]|"
    r"联合出品\s*[:：]|"
    r"20\d{2}年\d{1,2}月作品"
    r")"
)
_ZH_CAST_ROLE_RE = re.compile(r"[\u4e00-\u9fff]{2,5}饰[\u4e00-\u9fff]{2,10}")
_ZH_HOUSEHOLD_LIST_RE = re.compile(r"(?:[\u4e00-\u9fff]{2,6}户[、,，]\s*){2,}")

# English end-credit / crew patterns
_EN_CREDIT_RE = re.compile(
    r"(?:"
    r"^\s*(?:producer|director|writer|editor|cinematography|makeup|costume|props|music|cast|starring)\s*[:：]|"
    r"\b(?:directed|written|produced|edited)\s+by\b"
    r")",
    re.IGNORECASE | re.MULTILINE,
)


def _is_single_text_credit(text: Optional[str]) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False
    if _VI_CREDIT_RE.search(raw) or _ZH_CREDIT_RE.search(raw) or _EN_CREDIT_RE.search(raw):
        return True
    if len(_VI_CAST_ROLE_RE.findall(raw)) >= 2 or len(_ZH_CAST_ROLE_RE.findall(raw)) >= 2:
        return True
    if _VI_HOUSEHOLD_LIST_RE.search(raw) or _ZH_HOUSEHOLD_LIST_RE.search(raw):
        return True
    return False


def is_credit_or_metadata_line(*texts: Optional[str]) -> bool:
    """Detect end-credit / cast / crew / household OCR cards across VI/ZH/EN text.

    Accepts one or more text fields (e.g. original_text, translated_text) so OCR,
    translation, subtitle validation, and dubbing all apply the exact same rule.
    """
    return any(_is_single_text_credit(t) for t in texts)
