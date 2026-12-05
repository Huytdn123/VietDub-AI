from __future__ import annotations

from typing import Dict, List

from app.providers.base import TranslationContext

CORE_TRANSLATION_PRINCIPLE = (
    "Nguyên tắc cốt lõi: Được quyền dịch thoát ý, nhưng không được phép thoát nghĩa; "
    "ưu tiên tiếng Việt tự nhiên như lời người Việt thực sự nói, đúng cảm xúc và ngắn gọn để dễ đọc trên video."
)

TRANSLATION_STYLE_DESCRIPTIONS: Dict[str, str] = {
    "natural": (
        "Natural Contextual Translation (Dịch tự nhiên theo ngữ cảnh — mặc định): "
        "Ưu tiên tiếng Việt tự nhiên, giàu ngữ cảnh và truyền tải đúng cảm xúc như lời người Việt thực sự nói; "
        "được quyền linh hoạt thay đổi cấu trúc câu và thành ngữ (thoát ý) để câu mượt mà, truyền cảm, nhưng tuyệt đối không thoát nghĩa hay tự sáng tác thông tin."
    ),
    "formal": "Tiếng Việt trang trọng, chuẩn mực, phù hợp hội nghị, phát biểu, tin tức hoặc doanh nghiệp; vẫn giữ sự tự nhiên và đúng nghĩa gốc.",
    "casual": "Tiếng Việt thân mật, gần gũi, tự nhiên như giao tiếp đời thường của người Việt, đúng sắc thái và không thêm bớt ý.",
    "documentary": "Tiếng Việt chuẩn phim tài liệu, mạch lạc, trang nhã, giàu thông tin và giữ đúng tinh thần khách quan của bản gốc.",
    "movie_tv": "Tiếng Việt dùng cho phim ảnh/truyền hình: giàu cảm xúc, thoát ý tự nhiên đúng ngữ cảnh, giữ sắc thái nhân vật và xưng hô nhất quán.",
    "technical": "Tiếng Việt kỹ thuật/chuyên ngành: diễn đạt mạch lạc, chính xác thuật ngữ, giữ nguyên thuật ngữ tiếng Anh phổ biến khi cần thiết.",
    "educational": "Tiếng Việt sư phạm/giảng dạy: rõ ràng, dễ hiểu, giải thích tự nhiên và giữ chính xác nội dung cho người học.",
}


def build_translation_context(
    *,
    source_language: str,
    target_language: str,
    translation_style: str,
    context_summary: str,
    glossary: List[Dict[str, str]],
    characters: List[Dict[str, str]],
    all_segments: List[dict],
    batch_start_idx: int,
    batch_end_idx: int,
    window_before: int = 5,
    window_after: int = 3,
) -> TranslationContext:
    prev_slice = all_segments[max(0, batch_start_idx - window_before) : batch_start_idx]
    next_slice = all_segments[batch_end_idx : min(len(all_segments), batch_end_idx + window_after)]

    previous_segments = [
        {
            "speaker": s.get("speaker_id") or "",
            "original": s.get("original_text") or "",
            "vietnamese": s.get("translated_text") or "",
        }
        for s in prev_slice
    ]
    following_segments = [
        {
            "speaker": s.get("speaker_id") or "",
            "original": s.get("original_text") or "",
        }
        for s in next_slice
    ]

    return TranslationContext(
        source_language=source_language,
        target_language=target_language,
        translation_style=translation_style,
        context_summary=context_summary,
        glossary=glossary,
        characters=characters,
        previous_segments=previous_segments,
        following_segments=following_segments,
    )
