from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class PlannedChunk:
    chunk_index: int
    start_seconds: float  # Actual audio cut start (includes overlap)
    end_seconds: float    # Actual audio cut end (includes overlap)
    overlap_start_seconds: float  # Logical core start belonging primarily to this chunk
    overlap_end_seconds: float    # Logical core end belonging primarily to this chunk


def _find_best_silence_boundary(
    target: float,
    silences: List[Tuple[float, float]],
    search_min: float,
    search_max: float,
) -> float:
    best_mid = target
    best_score = -1.0
    for s_start, s_end in silences:
        mid = (s_start + s_end) / 2.0
        if search_min <= mid <= search_max:
            duration = max(0.0, s_end - s_start)
            dist = abs(mid - target)
            # Prefer longer silences closer to the target cut time
            score = duration * 10.0 - dist * 0.15
            if score > best_score:
                best_score = score
                best_mid = mid
    return round(best_mid, 3)


def plan_audio_chunks(
    total_duration_seconds: float,
    silences: List[Tuple[float, float]],
    chunk_duration_seconds: int = 600,
    overlap_seconds: int = 10,
    max_provider_seconds: int = 1750,
) -> List[PlannedChunk]:
    """
    Split long audio into overlapping chunks aligned to natural silences.
    Respects provider max duration ceilings automatically.
    """
    if total_duration_seconds <= 0:
        return [
            PlannedChunk(
                chunk_index=0,
                start_seconds=0.0,
                end_seconds=1.0,
                overlap_start_seconds=0.0,
                overlap_end_seconds=1.0,
            )
        ]

    overlap = max(0, min(overlap_seconds, 60))
    effective_max = max(60, max_provider_seconds - overlap)
    target_len = max(30, min(chunk_duration_seconds, effective_max))

    if total_duration_seconds <= target_len + overlap:
        dur = round(total_duration_seconds, 3)
        return [
            PlannedChunk(
                chunk_index=0,
                start_seconds=0.0,
                end_seconds=dur,
                overlap_start_seconds=0.0,
                overlap_end_seconds=dur,
            )
        ]

    core_boundaries: List[float] = [0.0]
    cursor = 0.0
    while total_duration_seconds - cursor > target_len + 15.0:
        ideal = cursor + target_len
        search_min = max(cursor + max(20.0, target_len * 0.65), ideal - 35.0)
        search_max = min(total_duration_seconds - 10.0, ideal + 15.0)
        cut = _find_best_silence_boundary(ideal, silences, search_min, search_max)
        if cut <= cursor + 15.0:
            cut = min(total_duration_seconds, ideal)
        core_boundaries.append(round(cut, 3))
        cursor = cut

    core_boundaries.append(round(total_duration_seconds, 3))

    chunks: List[PlannedChunk] = []
    half_overlap = overlap / 2.0
    for idx in range(len(core_boundaries) - 1):
        core_start = core_boundaries[idx]
        core_end = core_boundaries[idx + 1]
        actual_start = 0.0 if idx == 0 else round(max(0.0, core_start - half_overlap), 3)
        actual_end = (
            round(total_duration_seconds, 3)
            if idx == len(core_boundaries) - 2
            else round(min(total_duration_seconds, core_end + half_overlap), 3)
        )
        chunks.append(
            PlannedChunk(
                chunk_index=idx,
                start_seconds=actual_start,
                end_seconds=actual_end,
                overlap_start_seconds=core_start,
                overlap_end_seconds=core_end,
            )
        )
    return chunks
