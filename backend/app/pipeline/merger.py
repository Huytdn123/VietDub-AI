from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class MergedSegment:
    start_seconds: float
    end_seconds: float
    original_text: str
    speaker_id: Optional[str] = None
    confidence: Optional[float] = None
    region_id: str = "default"
    bbox: Optional[Dict[str, float]] = None


def _norm(text: str) -> str:
    return " ".join(text.lower().strip().split())


def _collapsed_alnum(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def _is_similar_or_subset(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    if difflib.SequenceMatcher(None, na, nb).ratio() >= 0.72:
        return True
    ca, cb = _collapsed_alnum(na), _collapsed_alnum(nb)
    if len(ca) >= 6 and len(cb) >= 6 and (ca in cb or cb in ca or difflib.SequenceMatcher(None, ca, cb).ratio() >= 0.80):
        return True
    return False


def merge_chunk_transcripts(
    chunk_outputs: List[dict],
) -> List[MergedSegment]:
    """
    Merge per-chunk transcript cues back onto the real video timeline.
    Each entry in `chunk_outputs` contains:
      - start_seconds (actual cut start)
      - overlap_start_seconds (core start)
      - overlap_end_seconds (core end)
      - is_last (bool)
      - segments: list of dicts {start_seconds, end_seconds, text, speaker_id, confidence}
    """
    ordered_chunks = sorted(chunk_outputs, key=lambda c: c["chunk_index"])
    merged: List[MergedSegment] = []

    for idx, ch in enumerate(ordered_chunks):
        offset = float(ch["start_seconds"])
        core_start = float(ch["overlap_start_seconds"])
        core_end = float(ch["overlap_end_seconds"])
        is_first = idx == 0
        is_last = idx == len(ordered_chunks) - 1

        for raw in ch.get("segments") or []:
            text = (raw.get("text") or "").strip()
            if not text:
                continue

            abs_start = round(max(0.0, offset + float(raw["start_seconds"])), 3)
            abs_end = round(max(abs_start + 0.15, offset + float(raw["end_seconds"])), 3)
            midpoint = (abs_start + abs_end) / 2.0

            # Keep segments whose midpoint belongs to this chunk's core window
            if not is_first and midpoint < core_start - 0.1:
                continue
            if not is_last and midpoint > core_end + 0.1:
                continue

            candidate = MergedSegment(
                start_seconds=abs_start,
                end_seconds=abs_end,
                original_text=text,
                speaker_id=raw.get("speaker_id"),
                confidence=raw.get("confidence"),
                region_id=str(raw.get("region_id") or "default"),
                bbox=raw.get("bbox") if isinstance(raw.get("bbox"), dict) else None,
            )

            if merged:
                prev = merged[-1]
                time_overlap = min(prev.end_seconds, candidate.end_seconds) - max(
                    prev.start_seconds, candidate.start_seconds
                )
                gap = candidate.start_seconds - prev.end_seconds
                if (time_overlap > -1.2) and _is_similar_or_subset(prev.original_text, candidate.original_text):
                    # Always preserve full display interval so no subtitle disappears on screen
                    prev.end_seconds = max(prev.end_seconds, candidate.end_seconds)
                    if len(candidate.original_text) > len(prev.original_text):
                        prev.original_text = candidate.original_text
                        if candidate.bbox is not None:
                            prev.bbox = candidate.bbox
                            if prev.region_id == candidate.region_id or candidate.region_id == "bottom":
                                prev.region_id = candidate.region_id
                    continue

                # Avoid accidental micro-overlap at chunk seam while keeping independent regions intact
                if prev.region_id == candidate.region_id and candidate.start_seconds < prev.end_seconds and prev.end_seconds - candidate.start_seconds <= 0.35:
                    candidate.start_seconds = round(prev.end_seconds + 0.02, 3)
                    if candidate.end_seconds <= candidate.start_seconds:
                        candidate.end_seconds = round(candidate.start_seconds + 0.25, 3)

            merged.append(candidate)

    return merged
