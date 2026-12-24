"""Audio-only Speaker Diarization & Embedding Bank Engine (sherpa-onnx).

Strictly audio-only: ZERO face detection, tracking, LR-ASD, or visual matching.
Supports both live-action videos and Donghua/animation, off-screen speakers, and narration.
Uses existing Pyannote Segmentation 3.0 INT8 (MIT) + 3D-Speaker CAM++ zh_en (Apache-2.0).
"""
from __future__ import annotations

import gc
import hashlib
import importlib
import logging
import math
import os
import subprocess
import tempfile
import time
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from app.config import get_ffmpeg_path, get_settings

logger = logging.getLogger(__name__)

SEG_MODEL_NAME = "pyannote_seg_3_0_int8.onnx"
EMB_MODEL_NAME = "3dspeaker_campplus_zh_en_16k.onnx"
EMB2_MODEL_NAME = "wespeaker_zh_cnceleb_resnet34_LM.onnx"
GENDER_MODEL_NAME = "voice_gender_ecapa_q8.onnx"
TARGET_SR = 16000

SPEAKER_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    SEG_MODEL_NAME: {
        "url": "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.int8.onnx",
        "sha256": "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
        "expected_bytes": 1540506,
        "license": "MIT",
        "optional": False,
    },
    EMB_MODEL_NAME: {
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "sha256": "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
        "expected_bytes": 28281165,
        "license": "Apache-2.0",
        "optional": False,
    },
    EMB2_MODEL_NAME: {
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_zh_cnceleb_resnet34_LM.onnx",
        "sha256": "ad912392602573e08dc7a9f53da5b64588413ac135d62490b86ead7eb6e28381",
        "expected_bytes": 26530587,
        "license": "Apache-2.0",
        "optional": True,
    },
    GENDER_MODEL_NAME: {
        "url": "https://huggingface.co/Alice-Sabrina-Ivy/voice-gender-classifier-onnx-q8/resolve/main/onnx/model_quantized.onnx",
        "sha256": "33a7f84f17d5ceee61aae8b23488e06fc1e3295a44eaf7eb5744f3e01e380784",
        "expected_bytes": 15779619,
        "license": "MIT",
        "optional": True,
    },
}

# Thresholds grounded in real multi-video validation (ae33 drama + Nhac singing)
DEFAULT_CLUSTER_THRESHOLD = 0.78
# Stage-2 post-clustering consolidation merges over-split copies of the same speaker
# caused by emotion/shouting/distance while keeping distinct speakers safely separated.
CONSOLIDATE_MERGE_SIM = 0.65
CONSOLIDATE_TOP3_MIN_SIM = 0.55
CONSOLIDATE_MAX_F0_RATIO = 1.42
CONSOLIDATE_MICRO_MAX_TURNS = 3
CONSOLIDATE_MICRO_MAX_SEC = 7.0
CONSOLIDATE_MICRO_SIM = 0.58
CONSOLIDATE_MICRO_MAX_F0_RATIO = 1.38
AMBIGUOUS_TURN_CONF_MIN = 0.42
ANCHOR_MIN_DURATION_SEC = 0.80
ANCHOR_MIN_RMS = 0.015
RERUN_MATCH_MIN_SIM = 0.76
RERUN_MATCH_MIN_MARGIN = 0.06

# Dual-model (CAM++ + WeSpeaker CN-Celeb ResNet34-LM) Conservative Auditor & Intra-Turn Detector
INTRATURN_MIN_SEC = 1.60
INTRATURN_WIN_SEC = 0.95
INTRATURN_HOP_SEC = 0.18
INTRATURN_CHANGE_COS_THR = 0.45
INTRATURN_MIN_SUBTURN_SEC = 0.55
AUDITOR_ANCHOR_MIN_SEC = 0.90
AUDITOR_SUSPECT_P10_THR = 0.34
AUDITOR_SUSPECT_MED_THR = 0.45
AUDITOR_MIN_AGREEMENT = 0.80
AUDITOR_MIN_SEP_GAP = 0.16
AUDITOR_MAX_CENTROID_SIM = 0.38
AUDITOR_REASSIGN_MIN_M1 = 0.50
AUDITOR_REASSIGN_MIN_M2 = 0.48
AUDITOR_REASSIGN_MIN_MARGIN = 0.15


def check_speaker_models() -> Dict[str, Any]:
    """Verify required core ONNX models + optional WeSpeaker cross-check model."""
    models_dir = get_settings().speaker_models_dir
    seg_path = models_dir / SEG_MODEL_NAME
    emb_path = models_dir / EMB_MODEL_NAME
    emb2_path = models_dir / EMB2_MODEL_NAME
    gender_path = models_dir / GENDER_MODEL_NAME
    missing: List[str] = []
    missing_optional: List[str] = []
    if not seg_path.is_file() or seg_path.stat().st_size < 100_000:
        missing.append(SEG_MODEL_NAME)
    if not emb_path.is_file() or emb_path.stat().st_size < 1_000_000:
        missing.append(EMB_MODEL_NAME)
    emb2_ok = emb2_path.is_file() and emb2_path.stat().st_size >= 1_000_000
    if not emb2_ok:
        missing_optional.append(EMB2_MODEL_NAME)
    gender_ok = gender_path.is_file() and gender_path.stat().st_size >= 1_000_000
    if not gender_ok:
        missing_optional.append(GENDER_MODEL_NAME)
    deps_ok = True
    dep_error: Optional[str] = None
    try:
        importlib.import_module("sherpa_onnx")
        importlib.import_module("soundfile")
    except Exception as exc:
        deps_ok = False
        dep_error = str(exc)
    return {
        "ready": len(missing) == 0 and deps_ok,
        "models_dir": str(models_dir),
        "seg_model_path": str(seg_path),
        "emb_model_path": str(emb_path),
        "secondary_emb_model_path": str(emb2_path),
        "secondary_emb_ready": emb2_ok and deps_ok,
        "gender_model_path": str(gender_path),
        "gender_model_ready": gender_ok,
        "missing_models": missing,
        "missing_optional_models": missing_optional,
        "dependencies_ok": deps_ok,
        "dependency_error": dep_error,
        "seg_size_mb": round(seg_path.stat().st_size / (1024 * 1024), 2) if seg_path.is_file() else 0.0,
        "emb_size_mb": round(emb_path.stat().st_size / (1024 * 1024), 2) if emb_path.is_file() else 0.0,
        "secondary_emb_size_mb": round(emb2_path.stat().st_size / (1024 * 1024), 2) if emb2_path.is_file() else 0.0,
        "gender_size_mb": round(gender_path.stat().st_size / (1024 * 1024), 2) if gender_path.is_file() else 0.0,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_speaker_models(*, force: bool = False, timeout_sec: float = 120.0) -> Dict[str, Any]:
    """Download missing (or force-redownload) audio-only diarization ONNX models with SHA-256 verification."""
    models_dir = get_settings().speaker_models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    downloaded: List[str] = []
    skipped: List[str] = []

    for fname, spec in SPEAKER_MODEL_SPECS.items():
        target = models_dir / fname
        if not force and target.is_file() and target.stat().st_size == spec["expected_bytes"]:
            if _sha256_file(target) == spec["sha256"]:
                skipped.append(fname)
                continue

        part = target.with_suffix(".onnx.part")
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "VietDub-AI/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp, part.open("wb") as out_f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
            digest = _sha256_file(part)
            if digest != spec["sha256"]:
                part.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Checksum SHA-256 của {fname} không khớp (nhận {digest[:12]}..., kỳ vọng {spec['sha256'][:12]}...)."
                )
            part.replace(target)
            downloaded.append(fname)
            logger.info("Downloaded speaker model %s (%d bytes, sha256 verified).", fname, target.stat().st_size)
        except Exception:
            part.unlink(missing_ok=True)
            raise

    status = check_speaker_models()
    return {
        "ok": status["ready"],
        "downloaded": downloaded,
        "skipped": skipped,
        "models": status,
    }


def extract_16k_mono_wav(source_path: Path, out_wav: Path, *, audio_stream_index: Optional[int] = None) -> Path:
    """Extract clean 16 kHz mono PCM16 WAV via ffmpeg without loading full media into Python RAM."""
    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg để tách audio 16 kHz cho phân tích người nói.")
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source_path)]
    if audio_stream_index is not None:
        cmd += ["-map", f"0:a:{audio_stream_index}"]
    else:
        cmd += ["-map", "0:a:0?"]
    cmd += ["-vn", "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", str(out_wav)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    if res.returncode != 0 or not out_wav.is_file() or out_wav.stat().st_size < 100:
        raise RuntimeError(f"FFmpeg tách audio 16kHz thất bại: {(res.stderr or '').strip()[:300]}")
    return out_wav


def stream_audio_sample_wav_bytes(source_path: Path, start_s: float, end_s: float) -> bytes:
    """Stream a short WAV clip directly from original audio/video via ffmpeg (0 duplicate files on disk)."""
    ffmpeg = get_ffmpeg_path()
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg để phát mẫu giọng gốc.")
    start_clamped = max(0.0, float(start_s))
    dur_clamped = max(0.3, min(15.0, float(end_s) - start_clamped))
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_clamped:.3f}",
        "-t",
        f"{dur_clamped:.3f}",
        "-i",
        str(source_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SR),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False, timeout=30)
    if res.returncode != 0 or len(res.stdout) < 44:
        raise RuntimeError("Không thể trích đoạn âm thanh mẫu từ nguồn gốc.")
    return res.stdout


def estimate_f0_hz(sig: np.ndarray, sr: int = TARGET_SR) -> Optional[float]:
    """Conservative autocorrelation F0 estimator for pitch hint (never asserts true gender/age)."""
    if len(sig) < int(0.05 * sr):
        return None
    hop = int(0.025 * sr)
    win_len = int(0.04 * sr)
    f0s: List[float] = []
    for s in range(0, len(sig) - win_len, hop):
        fr = sig[s : s + win_len]
        fr = fr - float(np.mean(fr))
        if float(np.sqrt(np.mean(fr * fr))) < 0.012:
            continue
        win = np.hanning(len(fr)).astype(np.float32)
        nfft = 1 << int(math.ceil(math.log2(2 * len(fr))))
        spec = np.fft.rfft(fr * win, n=nfft)
        acf = np.fft.irfft(spec * np.conj(spec), n=nfft)[: len(fr)]
        if acf[0] <= 1e-8:
            continue
        acf /= acf[0]
        lo = max(1, int(sr / 390))
        hi = min(len(fr) - 1, int(sr / 75))
        if hi <= lo + 2:
            continue
        sub = acf[lo:hi]
        max_pk = float(np.max(sub))
        if max_pk < 0.38:
            continue
        # Octave-safe peak selection: pick longest lag (lowest F0) local peak >= 0.85 * max_pk
        thr = max(0.38, 0.85 * max_pk)
        chosen_pk = int(np.argmax(sub))
        for idx_k in range(len(sub) - 2, 0, -1):
            if sub[idx_k] >= thr and sub[idx_k] >= sub[idx_k - 1] and sub[idx_k] >= sub[idx_k + 1]:
                chosen_pk = idx_k
                break
        f0s.append(float(sr) / float(lo + chosen_pk))
    return float(np.median(f0s)) if len(f0s) >= 2 else None


def estimate_vocal_group(f0_med: Optional[float]) -> Tuple[str, str, float]:
    """Return (vocal_group_hint, pitch_band, confidence). Overlap zone stays uncertain."""
    if f0_med is None:
        return "uncertain", "unknown", 0.0
    if f0_med < 145.0:
        return "male_like", "low", round(min(0.90, 0.55 + (145.0 - f0_med) / 90.0), 2)
    if f0_med > 205.0:
        return "female_like", "high", round(min(0.90, 0.55 + (f0_med - 205.0) / 110.0), 2)
    return "uncertain", "mid", 0.40


def serialize_embedding(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr = arr / norm
    return arr.tobytes()


def deserialize_embedding(blob: bytes) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.float32).copy()
    norm = float(np.linalg.norm(arr))
    if norm > 1e-8:
        arr /= norm
    return arr


def _anchor_quality_score(duration_s: float, rms: float, f0_ok: bool, is_overlap: bool) -> float:
    if is_overlap or duration_s < 0.45 or rms < 0.008:
        return 0.10
    dur_score = min(1.0, duration_s / 3.0)
    rms_score = min(1.0, rms / 0.08)
    f0_bonus = 0.15 if f0_ok else 0.0
    return round(min(1.0, 0.55 * dur_score + 0.30 * rms_score + f0_bonus), 3)


def _match_clusters_to_existing_uuids(
    new_clusters: Dict[str, List[np.ndarray]],
    existing_anchors: Dict[str, List[np.ndarray]],
) -> Tuple[Dict[str, str], Dict[str, float]]:
    """Match new diarized cluster anchor banks to persisted speaker_uuids.

    NEVER matches by sequential SPEAKER_00 label! Strictly requires cosine similarity >= threshold
    and unique 1-to-1 margin so a new person cannot steal an old speaker's UUID/voice.
    """
    if not new_clusters or not existing_anchors:
        return {}, {}

    scores: List[Tuple[float, str, str]] = []
    sim_matrix: Dict[str, Dict[str, float]] = defaultdict(dict)
    for new_label, new_embs in new_clusters.items():
        if not new_embs:
            continue
        new_mat = np.vstack(new_embs)
        for old_uuid, old_embs in existing_anchors.items():
            if not old_embs:
                continue
            old_mat = np.vstack(old_embs)
            pair = new_mat @ old_mat.T
            flat = np.sort(pair.reshape(-1))[::-1]
            top_k = min(3, len(flat))
            sim = float(np.mean(flat[:top_k]))
            sim_matrix[new_label][old_uuid] = sim
            if sim >= RERUN_MATCH_MIN_SIM:
                scores.append((sim, new_label, old_uuid))

    scores.sort(key=lambda x: x[0], reverse=True)
    matched: Dict[str, str] = {}
    matched_sim: Dict[str, float] = {}
    used_old: set[str] = set()

    for sim, new_label, old_uuid in scores:
        if new_label in matched or old_uuid in used_old:
            continue
        runner_up = max(
            (s for u, s in sim_matrix[new_label].items() if u != old_uuid),
            default=-1.0,
        )
        if runner_up >= 0.0 and (sim - runner_up) < RERUN_MATCH_MIN_MARGIN:
            continue
        matched[new_label] = old_uuid
        matched_sim[new_label] = round(sim, 3)
        used_old.add(old_uuid)

    return matched, matched_sim


def _is_f0_scream_or_outlier(f0_hz: Optional[float], cluster_f0s: List[float]) -> bool:
    if f0_hz is None or len(cluster_f0s) < 4:
        return False
    med = float(np.median(cluster_f0s))
    if med <= 1.0:
        return False
    return f0_hz > med * 1.55 or f0_hz < med * 0.62


def _consolidate_over_split_clusters(raw_turns: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Two-stage post-clustering consolidation to fix over-splitting without merging distinct voices.

    Stage A (high-confidence agglomerative merge): merges pairs whose anchor centroid cosine sim >= 0.65
    (with top-3 pairwise overlap >= 0.55 when both have >=3 anchors, and F0 ratio <= 1.65).
    Stage B (micro-fragment absorption): folds tiny <=3-turn / <=7s noise clusters into the closest
    major cluster (>=4 turns or >=10s) when sim >= 0.52 and F0 ratio <= 1.55; absorbed turns are marked
    non-anchor so they never pollute the major speaker's anchor bank.
    """
    clusters: Dict[str, Dict[str, Any]] = {}
    for idx, tr in enumerate(raw_turns):
        lbl = tr["speaker_label"]
        c = clusters.get(lbl)
        if c is None:
            c = {"idxs": [], "anchors": [], "all_embs": [], "f0s": [], "dur": 0.0}
            clusters[lbl] = c
        c["idxs"].append(idx)
        c["dur"] += float(tr["duration_seconds"])
        if tr.get("f0_hz") is not None:
            c["f0s"].append(float(tr["f0_hz"]))
            c.setdefault("f0_rms_pairs", []).append((float(tr["f0_hz"]), float(tr.get("rms_energy", 0.0))))
        emb = tr.get("embedding")
        if emb is not None:
            c["all_embs"].append(emb)
            if tr.get("is_anchor"):
                c["anchors"].append(emb)

    def _centroid(c: Dict[str, Any]) -> Optional[np.ndarray]:
        arr = c["anchors"] if c["anchors"] else c["all_embs"]
        if not arr:
            return None
        m = np.mean(arr, axis=0)
        n = float(np.linalg.norm(m))
        return (m / n) if n > 1e-8 else None

    def _med_f0(c: Dict[str, Any]) -> Optional[float]:
        pairs = c.get("f0_rms_pairs") or []
        if len(pairs) >= 4:
            med_rms = float(np.median([r for _, r in pairs]))
            calm = [f for f, r in pairs if r <= max(0.05, med_rms * 1.6)]
            if len(calm) >= 2:
                return float(np.median(calm))
        return float(np.median(c["f0s"])) if len(c["f0s"]) >= 2 else None

    merges_count = 0
    absorbs_count = 0

    # Stage A: Greedy agglomerative same-speaker merge (highest centroid cosine similarity first)
    while len(clusters) > 1:
        best: Optional[Tuple[float, str, str]] = None
        keys = sorted(clusters.keys())
        cents = {k: _centroid(clusters[k]) for k in keys}
        for i in range(len(keys)):
            a = keys[i]
            ca = cents[a]
            if ca is None:
                continue
            for j in range(i + 1, len(keys)):
                b = keys[j]
                cb = cents[b]
                if cb is None:
                    continue
                sim = float(np.dot(ca, cb))
                if sim < CONSOLIDATE_MERGE_SIM:
                    continue
                fa, fb = _med_f0(clusters[a]), _med_f0(clusters[b])
                if fa and fb and len(clusters[a]["f0s"]) >= 3 and len(clusters[b]["f0s"]) >= 3:
                    ratio = max(fa, fb) / max(1.0, min(fa, fb))
                    if ratio > CONSOLIDATE_MAX_F0_RATIO:
                        continue
                ea = clusters[a]["anchors"] or clusters[a]["all_embs"]
                eb = clusters[b]["anchors"] or clusters[b]["all_embs"]
                if len(ea) >= 3 and len(eb) >= 3:
                    pair = np.vstack(ea) @ np.vstack(eb).T
                    flat = np.sort(pair.reshape(-1))[::-1]
                    top3 = float(np.mean(flat[: min(3, len(flat))]))
                    if top3 < CONSOLIDATE_TOP3_MIN_SIM:
                        continue
                if best is None or sim > best[0]:
                    best = (sim, a, b)
        if best is None:
            break
        sim, a, b = best
        # Merge smaller cluster into larger one
        if len(clusters[b]["idxs"]) > len(clusters[a]["idxs"]):
            a, b = b, a
        logger.info("Consolidation merge %s -> %s (centroid_sim=%.3f)", b, a, sim)
        clusters[a]["idxs"].extend(clusters[b]["idxs"])
        clusters[a]["anchors"].extend(clusters[b]["anchors"])
        clusters[a]["all_embs"].extend(clusters[b]["all_embs"])
        clusters[a]["f0s"].extend(clusters[b]["f0s"])
        clusters[a].setdefault("f0_rms_pairs", []).extend(clusters[b].get("f0_rms_pairs") or [])
        clusters[a]["dur"] += clusters[b]["dur"]
        del clusters[b]
        merges_count += 1

    # Stage B: Absorb tiny fragment clusters into closest major cluster (non-anchor!)
    small_keys = sorted(clusters.keys(), key=lambda x: (len(clusters[x]["idxs"]), clusters[x]["dur"]))
    for k in small_keys:
        if k not in clusters or len(clusters) <= 1:
            continue
        ck = clusters[k]
        if len(ck["idxs"]) > CONSOLIDATE_MICRO_MAX_TURNS or ck["dur"] > CONSOLIDATE_MICRO_MAX_SEC:
            continue
        cv = _centroid(ck)
        if cv is None:
            continue
        fk = _med_f0(ck)
        best_m: Optional[Tuple[float, str]] = None
        for m, cm in clusters.items():
            if m == k:
                continue
            if len(cm["idxs"]) < 4 and cm["dur"] < 10.0:
                continue
            mv = _centroid(cm)
            if mv is None:
                continue
            sim = float(np.dot(cv, mv))
            if sim < CONSOLIDATE_MICRO_SIM:
                continue
            fm = _med_f0(cm)
            if fk and fm and max(fk, fm) / max(1.0, min(fk, fm)) > CONSOLIDATE_MICRO_MAX_F0_RATIO:
                continue
            if best_m is None or sim > best_m[0]:
                best_m = (sim, m)
        if best_m is not None:
            sim, m = best_m
            logger.info("Consolidation absorb fragment %s (%d turns, %.1fs) -> %s (sim=%.3f)", k, len(ck["idxs"]), ck["dur"], m, sim)
            for t_idx in ck["idxs"]:
                raw_turns[t_idx]["is_anchor"] = False
            clusters[m]["idxs"].extend(ck["idxs"])
            clusters[m]["dur"] += ck["dur"]
            del clusters[k]
            absorbs_count += 1

    # Stage B2: Auto-merge tiny 1-turn short clusters (<= 2.5s) into the closest major cluster
    # when both CAM++ and WeSpeaker agree (prevents orphan singleton cards like SPEAKER_11/12/14/15).
    def _centroid_m2(c: Dict[str, Any]) -> Optional[np.ndarray]:
        ms = [raw_turns[i]["embedding_m2"] for i in c["idxs"] if raw_turns[i].get("embedding_m2") is not None]
        if not ms:
            return None
        v = np.mean(ms, axis=0)
        n = float(np.linalg.norm(v))
        return (v / n).astype(np.float32) if n > 1e-8 else None

    for k in sorted(list(clusters.keys()), key=lambda x: clusters[x]["dur"]):
        if k not in clusters or len(clusters) <= 1:
            continue
        ck = clusters[k]
        if len(ck["idxs"]) != 1 or ck["dur"] > 2.5:
            continue
        cv = _centroid(ck)
        if cv is None:
            continue
        cv2 = _centroid_m2(ck)
        best_s1: Optional[Tuple[float, str]] = None
        for m, cm in clusters.items():
            if m == k:
                continue
            if len(cm["idxs"]) < 3 and cm["dur"] < 8.0:
                continue
            mv = _centroid(cm)
            if mv is None:
                continue
            s1 = float(np.dot(cv, mv))
            if s1 < 0.42:
                continue
            if cv2 is not None:
                mv2 = _centroid_m2(cm)
                if mv2 is not None and float(np.dot(cv2, mv2)) < 0.42:
                    continue
                s_rank = 0.5 * (s1 + float(np.dot(cv2, mv2))) if mv2 is not None else s1
            else:
                s_rank = s1
            if best_s1 is None or s_rank > best_s1[0]:
                best_s1 = (s_rank, m)
        if best_s1 is not None:
            s_rank, m = best_s1
            logger.info("Auto-merge 1-turn cluster %s (%.1fs) -> %s (dual_sim=%.3f)", k, ck["dur"], m, s_rank)
            for t_idx in ck["idxs"]:
                raw_turns[t_idx]["is_anchor"] = False
            clusters[m]["idxs"].extend(ck["idxs"])
            clusters[m]["dur"] += ck["dur"]
            del clusters[k]
            absorbs_count += 1

    # Relabel cleanly by descending total speech duration so primary characters get lowest indices
    ordered = sorted(clusters.items(), key=lambda kv: (-kv[1]["dur"], -len(kv[1]["idxs"]), kv[0]))
    for new_i, (_, cdata) in enumerate(ordered):
        new_lbl = f"SPEAKER_{new_i:02d}"
        for t_idx in cdata["idxs"]:
            raw_turns[t_idx]["speaker_label"] = new_lbl

    return {
        "merges": merges_count,
        "absorbs": absorbs_count,
        "final_clusters": len(ordered),
    }


def _cosine_sim_matrix_np(embs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    u = embs / norms
    return np.clip(u @ u.T, -1.0, 1.0)


def _binary_ahc_split(embs: np.ndarray) -> np.ndarray:
    """Pure-NumPy average-linkage cosine AHC forced to k=2 (zero scipy/sklearn deps)."""
    n = len(embs)
    if n < 2:
        return np.zeros(n, dtype=int)
    dist = np.clip(1.0 - _cosine_sim_matrix_np(embs), 0.0, 2.0)
    groups: List[List[int]] = [[i] for i in range(n)]
    while len(groups) > 2:
        m = len(groups)
        best_d = 1e9
        best_pair = (0, 1)
        for i in range(m):
            for j in range(i + 1, m):
                d = float(dist[np.ix_(groups[i], groups[j])].mean())
                if d < best_d:
                    best_d = d
                    best_pair = (i, j)
        a, b = best_pair
        groups[a] = groups[a] + groups[b]
        del groups[b]
    labels = np.zeros(n, dtype=int)
    for idx in groups[1]:
        labels[idx] = 1
    return labels


def _binary_agreement(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0:
        return 0.0
    same = float(np.mean(a == b))
    return max(same, 1.0 - same)


def _split_metrics_independent(embs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute intra-vs-inter cosine separation strictly within ONE model's embedding space."""
    sim = _cosine_sim_matrix_np(embs)
    i0 = np.where(labels == 0)[0]
    i1 = np.where(labels == 1)[0]
    if len(i0) == 0 or len(i1) == 0:
        return {"intra_med": 1.0, "inter_med": 1.0, "sep_gap": 0.0, "centroid_sim": 1.0}
    intra: List[float] = []
    for grp in (i0, i1):
        if len(grp) >= 2:
            sub = sim[np.ix_(grp, grp)]
            intra.extend(sub[np.triu_indices(len(grp), k=1)].tolist())
    inter = sim[np.ix_(i0, i1)].reshape(-1).tolist()
    c0 = embs[i0].mean(axis=0)
    c0 /= float(np.linalg.norm(c0) + 1e-8)
    c1 = embs[i1].mean(axis=0)
    c1 /= float(np.linalg.norm(c1) + 1e-8)
    intra_med = float(np.median(intra)) if intra else 1.0
    inter_med = float(np.median(inter)) if inter else 0.0
    return {
        "intra_med": round(intra_med, 3),
        "inter_med": round(inter_med, 3),
        "sep_gap": round(intra_med - inter_med, 3),
        "centroid_sim": round(float(np.dot(c0, c1)), 3),
    }


def _extract_embedding_for_clip(extractor: Any, clip: np.ndarray, *, min_sec: float = 0.45) -> Optional[np.ndarray]:
    if len(clip) < int(min_sec * TARGET_SR):
        return None
    st = extractor.create_stream()
    st.accept_waveform(sample_rate=TARGET_SR, waveform=clip)
    st.input_finished()
    if not extractor.is_ready(st):
        return None
    v = np.asarray(extractor.compute(st), dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(v)):
        return None
    nrm = float(np.linalg.norm(v))
    return (v / nrm) if nrm > 1e-8 else None


def detect_intraturn_change_dual(
    mono_16k: np.ndarray,
    start_s: float,
    end_s: float,
    *,
    emb_model_m1_path: Path,
    emb_model_m2_path: Path,
    num_threads: int = 4,
    win_sec: float = INTRATURN_WIN_SEC,
    hop_sec: float = INTRATURN_HOP_SEC,
    change_cos_thr: float = INTRATURN_CHANGE_COS_THR,
    min_subturn_sec: float = INTRATURN_MIN_SUBTURN_SEC,
) -> Dict[str, Any]:
    """Sequential dual-model sliding-window speaker-change detector inside ONE turn.

    Loads strictly 1 ONNX model at a time. Splits ONLY when BOTH CAM++ and WeSpeaker agree
    that similarity drops <= change_cos_thr at the split timestamp and both resulting sub-turns
    remain >= min_subturn_sec and distinctly separated in BOTH independent embedding spaces.
    """
    dur = float(end_s) - float(start_s)
    if dur < INTRATURN_MIN_SEC:
        return {"checked": False, "change_detected": False, "reason": "turn_too_short"}

    intervals: List[Tuple[float, float]] = []
    centers: List[float] = []
    t = float(start_s) + win_sec * 0.5
    while t <= float(end_s) - win_sec * 0.5 + 1e-6:
        intervals.append((max(float(start_s), t - win_sec * 0.5), min(float(end_s), t + win_sec * 0.5)))
        centers.append(round(t, 3))
        t += hop_sec
    if len(intervals) < 3:
        return {"checked": False, "change_detected": False, "reason": "too_few_windows"}

    import sherpa_onnx

    def _curve_for_model(mpath: Path) -> Tuple[List[float], List[Optional[np.ndarray]]]:
        ext = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(mpath), num_threads=max(1, min(8, int(num_threads)))
            )
        )
        try:
            vecs = [
                _extract_embedding_for_clip(ext, mono_16k[int(s * TARGET_SR) : int(e * TARGET_SR)], min_sec=0.35)
                for s, e in intervals
            ]
        finally:
            del ext
            gc.collect()
        curve: List[float] = []
        for idx in range(len(vecs)):
            li, ri = max(0, idx - 2), min(len(vecs) - 1, idx + 2)
            if li == ri or vecs[li] is None or vecs[ri] is None:
                curve.append(1.0)
            else:
                curve.append(round(float(np.dot(vecs[li], vecs[ri])), 3))
        return curve, vecs

    c2, _ = _curve_for_model(emb_model_m2_path)
    min_i2 = int(np.argmin(c2))
    # Short-circuit: if WeSpeaker sees no dip, skip loading CAM++ for this turn
    if c2[min_i2] > change_cos_thr:
        return {
            "checked": True,
            "change_detected": False,
            "split_time_s": None,
            "m2_min_cos": float(c2[min_i2]),
        }

    c1, _ = _curve_for_model(emb_model_m1_path)
    # Find best joint minimum where BOTH models agree independently
    best_idx = -1
    best_worst = 2.0
    for idx in range(len(centers)):
        sp = centers[idx]
        if (sp - start_s) < min_subturn_sec or (end_s - sp) < min_subturn_sec:
            continue
        if c1[idx] <= change_cos_thr and c2[idx] <= change_cos_thr:
            worst = max(c1[idx], c2[idx])
            if worst < best_worst:
                best_worst = worst
                best_idx = idx
    if best_idx < 0:
        return {
            "checked": True,
            "change_detected": False,
            "split_time_s": None,
            "m1_min_cos": float(min(c1)),
            "m2_min_cos": float(min(c2)),
        }

    split_s = centers[best_idx]
    # Final whole-subturn dual-model separation check
    def _subturn_cos(mpath: Path) -> Optional[float]:
        ext = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(mpath), num_threads=max(1, min(8, int(num_threads)))
            )
        )
        try:
            vl = _extract_embedding_for_clip(ext, mono_16k[int(start_s * TARGET_SR) : int(split_s * TARGET_SR)], min_sec=0.45)
            vr = _extract_embedding_for_clip(ext, mono_16k[int(split_s * TARGET_SR) : int(end_s * TARGET_SR)], min_sec=0.45)
        finally:
            del ext
            gc.collect()
        return round(float(np.dot(vl, vr)), 3) if (vl is not None and vr is not None) else None

    sub_c1 = _subturn_cos(emb_model_m1_path)
    sub_c2 = _subturn_cos(emb_model_m2_path)
    confirmed = sub_c1 is not None and sub_c2 is not None and sub_c1 <= change_cos_thr and sub_c2 <= change_cos_thr
    return {
        "checked": True,
        "change_detected": confirmed,
        "split_time_s": split_s if confirmed else None,
        "m1_subturn_cos": sub_c1,
        "m2_subturn_cos": sub_c2,
        "m1_curve_cos": float(c1[best_idx]),
        "m2_curve_cos": float(c2[best_idx]),
    }


def _audit_and_recluster_dual_model(
    raw_turns: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Conservative Dual-Model Cluster Quality Auditor & Adaptive Re-Clustering.

    Uses independent cosine metrics on CAM++ (M1) and WeSpeaker ResNet34-LM (M2).
    Never blends uncalibrated cosine scores to decide a split.
    Never explodes a main cluster for noisy/emotional turns — only isolates clearly
    foreign subgroups when BOTH models agree >= 0.80, sep_gap >= 0.16, and centroid_sim <= 0.38.
    Tries re-assigning isolated turns to existing compatible clusters before creating a new speaker.
    """
    by_lbl: Dict[str, List[int]] = defaultdict(list)
    for i, tr in enumerate(raw_turns):
        by_lbl[tr["speaker_label"]].append(i)

    def _cluster_centroids(labels_filter: Optional[set[str]] = None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        grp: Dict[str, List[int]] = defaultdict(list)
        for i, tr in enumerate(raw_turns):
            lbl = tr["speaker_label"]
            if labels_filter and lbl not in labels_filter:
                continue
            if tr.get("embedding") is not None and tr.get("embedding_m2") is not None and tr["duration_seconds"] >= AUDITOR_ANCHOR_MIN_SEC and not tr["is_overlap"]:
                grp[lbl].append(i)
        for lbl, idxs in grp.items():
            c1 = np.mean([raw_turns[i]["embedding"] for i in idxs], axis=0)
            c1 /= float(np.linalg.norm(c1) + 1e-8)
            c2 = np.mean([raw_turns[i]["embedding_m2"] for i in idxs], axis=0)
            c2 /= float(np.linalg.norm(c2) + 1e-8)
            out[lbl] = (c1, c2)
        return out

    auditor_splits = 0
    auditor_reassigned = 0
    auditor_kept_uncertain = 0
    next_spk_num = max(
        (int(lbl.split("_")[1]) for lbl in by_lbl if lbl.startswith("SPEAKER_") and lbl.split("_")[1].isdigit()),
        default=0,
    ) + 1

    for lbl in sorted(by_lbl.keys()):
        anchors = [
            i for i in by_lbl[lbl]
            if raw_turns[i]["duration_seconds"] >= AUDITOR_ANCHOR_MIN_SEC
            and not raw_turns[i]["is_overlap"]
            and raw_turns[i].get("embedding") is not None
            and raw_turns[i].get("embedding_m2") is not None
        ]
        if len(anchors) < 2:
            continue

        X1 = np.vstack([raw_turns[i]["embedding"] for i in anchors])
        X2 = np.vstack([raw_turns[i]["embedding_m2"] for i in anchors])
        S1 = _cosine_sim_matrix_np(X1)
        S2 = _cosine_sim_matrix_np(X2)
        tri1 = S1[np.triu_indices(len(anchors), k=1)]
        tri2 = S2[np.triu_indices(len(anchors), k=1)]
        p10_m1, med_m1 = float(np.percentile(tri1, 10)), float(np.median(tri1))
        p10_m2, med_m2 = float(np.percentile(tri2, 10)), float(np.median(tri2))

        suspicious = (
            p10_m1 < AUDITOR_SUSPECT_P10_THR
            or med_m1 < AUDITOR_SUSPECT_MED_THR
            or p10_m2 < AUDITOR_SUSPECT_P10_THR
            or med_m2 < AUDITOR_SUSPECT_MED_THR
        )
        if not suspicious:
            continue

        lab1 = _binary_ahc_split(X1)
        lab2 = _binary_ahc_split(X2)
        agree = _binary_agreement(lab1, lab2)
        m1_sep = _split_metrics_independent(X1, lab1)
        m2_sep = _split_metrics_independent(X2, lab1)

        # Conservative Dual-Model Split Gate: BOTH models evaluated strictly independently!
        n0, n1 = int((lab1 == 0).sum()), int((lab1 == 1).sum())
        is_main_split = (
            agree >= AUDITOR_MIN_AGREEMENT
            and m1_sep["sep_gap"] >= AUDITOR_MIN_SEP_GAP
            and m2_sep["sep_gap"] >= AUDITOR_MIN_SEP_GAP
            and m1_sep["centroid_sim"] <= AUDITOR_MAX_CENTROID_SIM
            and m2_sep["centroid_sim"] <= AUDITOR_MAX_CENTROID_SIM
        )
        # Allow singleton outlier isolation (e.g. #008 Teacher inside Grandma cluster) only when
        # BOTH models strongly agree it is foreign against the majority anchor turns.
        singleton_foreign = False
        if min(n0, n1) == 1 and agree >= AUDITOR_MIN_AGREEMENT:
            minor_lbl = 0 if n0 == 1 else 1
            major_idxs = np.where(lab1 != minor_lbl)[0]
            minor_pos = int(np.where(lab1 == minor_lbl)[0][0])
            max_m1_to_major = float(np.max(S1[minor_pos, major_idxs]))
            max_m2_to_major = float(np.max(S2[minor_pos, major_idxs]))
            if (
                m1_sep["centroid_sim"] <= AUDITOR_MAX_CENTROID_SIM
                and m2_sep["centroid_sim"] <= 0.42
                and max_m1_to_major <= 0.44
                and max_m2_to_major <= 0.44
            ):
                singleton_foreign = True

        # Compute minor subgroup centroid independently on M1 & M2
        minor_k = 0 if n0 <= n1 else 1
        minor_anchor_idxs = [anchors[pos] for pos in range(len(anchors)) if lab1[pos] == minor_k]
        major_anchor_idxs = [anchors[pos] for pos in range(len(anchors)) if lab1[pos] != minor_k]
        if not minor_anchor_idxs or not major_anchor_idxs:
            continue

        mc1 = np.mean([raw_turns[i]["embedding"] for i in minor_anchor_idxs], axis=0)
        mc1 /= float(np.linalg.norm(mc1) + 1e-8)
        mc2 = np.mean([raw_turns[i]["embedding_m2"] for i in minor_anchor_idxs], axis=0)
        mc2 /= float(np.linalg.norm(mc2) + 1e-8)

        own_c1 = np.mean([raw_turns[i]["embedding"] for i in major_anchor_idxs], axis=0)
        own_c1 /= float(np.linalg.norm(own_c1) + 1e-8)
        own_c2 = np.mean([raw_turns[i]["embedding_m2"] for i in major_anchor_idxs], axis=0)
        own_c2 /= float(np.linalg.norm(own_c2) + 1e-8)
        s1_own = float(np.dot(mc1, own_c1))
        s2_own = float(np.dot(mc2, own_c2))

        # Look for an existing compatible cluster B independently on BOTH M1 & M2
        other_cents = _cluster_centroids()
        best_target: Optional[str] = None
        best_pair_min = -1.0
        best_margins: Tuple[float, float] = (0.0, 0.0)
        for olbl, (oc1, oc2) in other_cents.items():
            if olbl == lbl:
                continue
            s1_o = float(np.dot(mc1, oc1))
            s2_o = float(np.dot(mc2, oc2))
            if s1_o >= AUDITOR_REASSIGN_MIN_M1 and s2_o >= AUDITOR_REASSIGN_MIN_M2:
                score_min = min(s1_o, s2_o)
                if score_min > best_pair_min:
                    best_pair_min = score_min
                    best_target = olbl
                    best_margins = (s1_o - s1_own, s2_o - s2_own)

        # Path B (Dual-Model Reassignment-Before-Split): move a misassigned outlier into a much
        # stronger existing cluster WITHOUT creating a new/singleton speaker and WITHOUT lowering
        # global split thresholds — requires full cross-model agreement, weak link to own major,
        # >= +0.15 margin on BOTH models independently, and leave-one-out stability >= 0.80.
        reassign_strong_home = False
        if (
            not (is_main_split or singleton_foreign)
            and best_target is not None
            and agree >= AUDITOR_MIN_AGREEMENT
            and best_margins[0] >= AUDITOR_REASSIGN_MIN_MARGIN
            and best_margins[1] >= AUDITOR_REASSIGN_MIN_MARGIN
        ):
            major_pos_arr = np.where(lab1 != minor_k)[0]
            minor_pos_arr = np.where(lab1 == minor_k)[0]
            max_m1_to_major = float(np.max(S1[np.ix_(minor_pos_arr, major_pos_arr)]))
            max_m2_to_major = float(np.max(S2[np.ix_(minor_pos_arr, major_pos_arr)]))
            loo_stable = True
            if len(major_pos_arr) >= 3:
                for drop_m in major_pos_arr:
                    keep = [k for k in range(len(anchors)) if k != int(drop_m)]
                    if _binary_agreement(_binary_ahc_split(X1[keep]), _binary_ahc_split(X2[keep])) < AUDITOR_MIN_AGREEMENT:
                        loo_stable = False
                        break
            if max_m1_to_major <= 0.44 and max_m2_to_major <= 0.44 and loo_stable:
                reassign_strong_home = True

        if not (is_main_split or singleton_foreign or reassign_strong_home):
            auditor_kept_uncertain += 1
            for i in by_lbl[lbl]:
                raw_turns[i]["auditor_flagged"] = True
            continue

        if best_target is not None:
            for ti in minor_anchor_idxs:
                raw_turns[ti]["speaker_label"] = best_target
            auditor_reassigned += len(minor_anchor_idxs)
            logger.info(
                "Auditor reassigned %d outlier turn(s) %s -> %s (min_dual_sim=%.3f, margins=+%.3f/+%.3f)",
                len(minor_anchor_idxs), lbl, best_target, best_pair_min, best_margins[0], best_margins[1],
            )
        else:
            new_lbl = f"SPEAKER_{next_spk_num:02d}"
            next_spk_num += 1
            for ti in minor_anchor_idxs:
                raw_turns[ti]["speaker_label"] = new_lbl
            auditor_splits += 1
            logger.info(
                "Auditor split %d anchor turn(s) %s -> %s (agree=%.2f, m1_gap=%.3f/csim=%.3f, m2_gap=%.3f/csim=%.3f)",
                len(minor_anchor_idxs), lbl, new_lbl, agree,
                m1_sep["sep_gap"], m1_sep["centroid_sim"], m2_sep["sep_gap"], m2_sep["centroid_sim"],
            )

    return {
        "auditor_splits": auditor_splits,
        "auditor_reassigned": auditor_reassigned,
        "auditor_kept_uncertain": auditor_kept_uncertain,
    }


def run_audio_diarization(
    *,
    source_audio_path: Path,
    audio_stream_index: Optional[int] = None,
    existing_anchor_embeddings: Optional[Dict[str, List[np.ndarray]]] = None,
    subtitle_intervals: Optional[List[Tuple[float, float]]] = None,
    cluster_threshold: float = DEFAULT_CLUSTER_THRESHOLD,
    num_threads: int = 4,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Run full audio-only speaker diarization and build UUID-keyed speakers, segments & embedding bank."""
    model_info = check_speaker_models()
    if not model_info["ready"]:
        reasons = []
        if model_info["missing_models"]:
            reasons.append(f"Thiếu model: {', '.join(model_info['missing_models'])} trong {model_info['models_dir']}")
        if not model_info["dependencies_ok"]:
            reasons.append(f"Thiếu thư viện Python: {model_info['dependency_error']}")
        raise RuntimeError("; ".join(reasons))

    sherpa_onnx = importlib.import_module("sherpa_onnx")
    sf = importlib.import_module("soundfile")

    if progress_cb:
        progress_cb(5.0, "Đang chuẩn bị âm thanh 16 kHz mono (FFmpeg)...")

    temp_root = get_settings().temp_dir
    temp_root.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_str = tempfile.mkstemp(prefix="diar16k_", suffix=".wav", dir=str(temp_root))
    os.close(tmp_fd)
    tmp_wav = Path(tmp_str)
    try:
        need_extract = True
        if source_audio_path.suffix.lower() == ".wav":
            try:
                info = sf.info(str(source_audio_path))
                if int(info.samplerate) == TARGET_SR and int(info.channels) == 1:
                    need_extract = False
            except Exception:
                need_extract = True
        wav_path = extract_16k_mono_wav(source_audio_path, tmp_wav, audio_stream_index=audio_stream_index) if need_extract else source_audio_path

        if cancel_check and cancel_check():
            raise InterruptedError("Đã hủy phân tích người nói.")

        if progress_cb:
            progress_cb(15.0, "Đang tải model phân tách giọng nói (pyannote-seg-3.0 INT8 + CAM++)...")

        audio_16k, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        mono = audio_16k.mean(axis=1).astype(np.float32)
        del audio_16k
        if int(sr) != TARGET_SR:
            raise RuntimeError(f"Expected 16 kHz audio, got {sr} Hz.")

        duration_sec = round(len(mono) / float(TARGET_SR), 2)

        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=model_info["seg_model_path"]
                ),
                num_threads=max(1, min(8, int(num_threads))),
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=model_info["emb_model_path"],
                num_threads=max(1, min(8, int(num_threads))),
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=-1,
                threshold=float(cluster_threshold),
            ),
            min_duration_on=0.25,
            min_duration_off=0.35,
        )
        if not cfg.validate():
            raise RuntimeError("Cấu hình sherpa-onnx diarization không hợp lệ.")

        if progress_cb:
            progress_cb(25.0, f"Đang phân tách người nói trên {duration_sec:.0f}s âm thanh (CPU)...")

        sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        if cancel_check and cancel_check():
            raise InterruptedError("Đã hủy phân tích người nói.")

        raw_segments = sd.process(mono).sort_by_start_time()
        del sd
        gc.collect()

        if cancel_check and cancel_check():
            raise InterruptedError("Đã hủy phân tích người nói.")

        if progress_cb:
            progress_cb(72.0, "Đang trích embedding neo & lọc đoạn nhiễu/hét/chồng lấn...")

        emb_extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=model_info["emb_model_path"],
                num_threads=max(1, min(8, int(num_threads))),
            )
        )

        raw_turns: List[Dict[str, Any]] = []
        f0_by_label: Dict[str, List[float]] = defaultdict(list)
        for seg in raw_segments:
            s_t = max(0.0, float(seg.start))
            e_t = max(s_t + 0.05, float(seg.end))
            dur_t = e_t - s_t
            spk_label = f"SPEAKER_{int(seg.speaker):02d}"
            i0 = max(0, int(s_t * TARGET_SR))
            i1 = min(len(mono), int(e_t * TARGET_SR))
            clip = mono[i0:i1]
            rms = float(np.sqrt(np.mean(clip * clip))) if len(clip) > 0 else 0.0
            f0 = estimate_f0_hz(clip, TARGET_SR) if len(clip) >= int(0.15 * TARGET_SR) else None
            if f0 is not None:
                f0_by_label[spk_label].append(f0)

            vec: Optional[np.ndarray] = None
            if len(clip) >= int(0.45 * TARGET_SR):
                st = emb_extractor.create_stream()
                st.accept_waveform(sample_rate=TARGET_SR, waveform=clip)
                st.input_finished()
                if emb_extractor.is_ready(st):
                    v = np.asarray(emb_extractor.compute(st), dtype=np.float32)
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-8:
                        vec = v / nrm

            raw_turns.append(
                {
                    "id": str(uuid.uuid4()),
                    "speaker_label": spk_label,
                    "start_time": round(s_t, 3),
                    "end_time": round(e_t, 3),
                    "duration_seconds": round(dur_t, 3),
                    "rms_energy": round(rms, 4),
                    "f0_hz": round(f0, 1) if f0 is not None else None,
                    "embedding": vec,
                    "is_overlap": False,
                }
            )

        # Load CAM++ and WeSpeaker ONCE simultaneously (~52 MB total on disk)
        # to eliminate repeated ONNX reloads during cross-verification and turn splitting.
        dual_stats: Dict[str, Any] = {
            "enabled": False,
            "model": EMB2_MODEL_NAME,
            "model_load_seconds": 0.0,
            "intraturn_splits": 0,
            "subtitle_boundary_splits": 0,
            "auditor_splits": 0,
            "auditor_reassigned": 0,
            "auditor_kept_uncertain": 0,
            "fallback_reason": None,
        }
        emb2_path = Path(model_info.get("secondary_emb_model_path") or "")
        emb2_ext: Any = None
        if model_info.get("secondary_emb_ready") and emb2_path.is_file():
            try:
                if progress_cb:
                    progress_cb(76.0, "Đang nạp đồng thời CAM++ & WeSpeaker ResNet34-LM (1 lượt CPU)...")
                t_m2_load = time.perf_counter()
                emb2_ext = sherpa_onnx.SpeakerEmbeddingExtractor(
                    sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                        model=str(emb2_path),
                        num_threads=max(1, min(8, int(num_threads))),
                    )
                )
                dual_stats["model_load_seconds"] = round(time.perf_counter() - t_m2_load, 3)
                for tr in raw_turns:
                    i0 = max(0, int(tr["start_time"] * TARGET_SR))
                    i1 = min(len(mono), int(tr["end_time"] * TARGET_SR))
                    tr["embedding_m2"] = _extract_embedding_for_clip(emb2_ext, mono[i0:i1], min_sec=0.45)
                dual_stats["enabled"] = True
            except Exception as exc:
                dual_stats["enabled"] = False
                dual_stats["fallback_reason"] = str(exc)
                logger.warning("WeSpeaker dual-model cross-check failed; falling back to CAM++ only: %s", exc)
                if emb2_ext is not None:
                    del emb2_ext
                    emb2_ext = None
                for tr in raw_turns:
                    tr.pop("embedding_m2", None)
        else:
            dual_stats["fallback_reason"] = "secondary_model_missing"

        # Single-pass dual-model turn splitting (reuses already-loaded CAM++ & WeSpeaker sessions)
        if dual_stats["enabled"] and emb2_ext is not None:
            try:
                sorted_subs = sorted(
                    [
                        (max(0.0, float(a)), max(0.0, float(b)))
                        for a, b in (subtitle_intervals or [])
                        if float(b) - float(a) >= 0.40
                    ],
                    key=lambda iv: (iv[0], iv[1]),
                )
                next_turns: List[Dict[str, Any]] = []
                handled_by_subs: set[int] = set()
                sub_split_counter = 0

                # Build provisional dual-model cluster centroids so split sub-turns snap to real existing speakers
                # instead of spawning orphan singleton clusters.
                _c1_by_lbl: Dict[str, List[np.ndarray]] = defaultdict(list)
                _c2_by_lbl: Dict[str, List[np.ndarray]] = defaultdict(list)
                for _t in raw_turns:
                    if _t.get("is_overlap") or _t["duration_seconds"] < 0.7:
                        continue
                    _lb = _t["speaker_label"]
                    if _t.get("embedding") is not None:
                        _c1_by_lbl[_lb].append(_t["embedding"])
                    if _t.get("embedding_m2") is not None:
                        _c2_by_lbl[_lb].append(_t["embedding_m2"])
                _existing_centroids: Dict[str, Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = {}
                for _lb in set(_c1_by_lbl) | set(_c2_by_lbl):
                    _m1 = np.mean(_c1_by_lbl[_lb], axis=0) if _c1_by_lbl.get(_lb) else None
                    if _m1 is not None and float(np.linalg.norm(_m1)) > 1e-8:
                        _m1 = (_m1 / float(np.linalg.norm(_m1))).astype(np.float32)
                    _m2 = np.mean(_c2_by_lbl[_lb], axis=0) if _c2_by_lbl.get(_lb) else None
                    if _m2 is not None and float(np.linalg.norm(_m2)) > 1e-8:
                        _m2 = (_m2 / float(np.linalg.norm(_m2))).astype(np.float32)
                    _existing_centroids[_lb] = (_m1, _m2)

                SUBTITLE_SPLIT_COS_THR = 0.38
                SUBTITLE_REASSIGN_COS_THR = 0.36

                # Pass A: Subtitle-boundary dual-model check for turns covering >= 2 subtitle lines
                if sorted_subs:
                    for ti, tr in enumerate(raw_turns):
                        if tr.get("is_overlap"):
                            next_turns.append(tr)
                            continue
                        s0, e0 = float(tr["start_time"]), float(tr["end_time"])
                        ov_subs = [
                            (sub_a, sub_b)
                            for sub_a, sub_b in sorted_subs
                            if min(e0, sub_b) - max(s0, sub_a) >= 0.35
                        ]
                        if len(ov_subs) < 2:
                            next_turns.append(tr)
                            continue
                        handled_by_subs.add(ti)
                        line_items: List[Dict[str, Any]] = []
                        for sub_a, sub_b in ov_subs:
                            cs = max(0.0, sub_a)
                            ce = max(cs + 0.05, sub_b)
                            i0 = max(0, int(cs * TARGET_SR))
                            i1 = min(len(mono), int(ce * TARGET_SR))
                            clip_l = mono[i0:i1]
                            if len(clip_l) < int(0.45 * TARGET_SR):
                                continue
                            v1 = _extract_embedding_for_clip(emb_extractor, clip_l, min_sec=0.45)
                            v2 = _extract_embedding_for_clip(emb2_ext, clip_l, min_sec=0.45)
                            f0_l = estimate_f0_hz(clip_l, TARGET_SR) if len(clip_l) >= int(0.15 * TARGET_SR) else None
                            rms_l = float(np.sqrt(np.mean(clip_l * clip_l))) if len(clip_l) > 0 else 0.0
                            line_items.append(
                                {
                                    "start_time": round(cs, 3),
                                    "end_time": round(ce, 3),
                                    "duration_seconds": round(ce - cs, 3),
                                    "rms_energy": round(rms_l, 4),
                                    "f0_hz": round(f0_l, 1) if f0_l is not None else None,
                                    "embedding": v1,
                                    "embedding_m2": v2,
                                }
                            )
                        if len(line_items) < 2:
                            next_turns.append(tr)
                            continue
                        # Group sequential subtitle lines; start a new sub-turn only when BOTH models disagree
                        groups: List[List[Dict[str, Any]]] = [[line_items[0]]]
                        for li in line_items[1:]:
                            prev = groups[-1][-1]
                            c1 = (
                                float(np.dot(prev["embedding"], li["embedding"]))
                                if prev["embedding"] is not None and li["embedding"] is not None
                                else 1.0
                            )
                            c2 = (
                                float(np.dot(prev["embedding_m2"], li["embedding_m2"]))
                                if prev["embedding_m2"] is not None and li["embedding_m2"] is not None
                                else 1.0
                            )
                            if c1 <= SUBTITLE_SPLIT_COS_THR and c2 <= SUBTITLE_SPLIT_COS_THR:
                                groups.append([li])
                            else:
                                groups[-1].append(li)
                        if len(groups) <= 1:
                            next_turns.append(tr)
                            continue
                        dual_stats["subtitle_boundary_splits"] += len(groups) - 1
                        dual_stats["intraturn_splits"] += len(groups) - 1
                        logger.info(
                            "Subtitle-boundary dual split %.3f-%.3fs -> %d sub-turns",
                            s0,
                            e0,
                            len(groups),
                        )
                        for g_idx, grp in enumerate(groups):
                            gs = grp[0]["start_time"]
                            ge = grp[-1]["end_time"]
                            clip_g = mono[max(0, int(gs * TARGET_SR)) : min(len(mono), int(ge * TARGET_SR))]
                            f0_g = (
                                grp[0]["f0_hz"]
                                if len(grp) == 1
                                else (estimate_f0_hz(clip_g, TARGET_SR) if len(clip_g) >= int(0.15 * TARGET_SR) else None)
                            )
                            rms_g = (
                                grp[0]["rms_energy"]
                                if len(grp) == 1
                                else (float(np.sqrt(np.mean(clip_g * clip_g))) if len(clip_g) > 0 else 0.0)
                            )
                            v1_g = grp[0]["embedding"] if len(grp) == 1 else _extract_embedding_for_clip(emb_extractor, clip_g, min_sec=0.45)
                            v2_g = grp[0]["embedding_m2"] if len(grp) == 1 else _extract_embedding_for_clip(emb2_ext, clip_g, min_sec=0.45)
                            # Snap each split sub-turn to the best matching existing speaker on BOTH models
                            best_lbl: Optional[str] = None
                            best_score = -1.0
                            if v1_g is not None and v2_g is not None:
                                for _cand_lbl, (_cm1, _cm2) in _existing_centroids.items():
                                    if _cm1 is None or _cm2 is None:
                                        continue
                                    _s1 = float(np.dot(v1_g, _cm1))
                                    _s2 = float(np.dot(v2_g, _cm2))
                                    if _s1 >= SUBTITLE_REASSIGN_COS_THR and _s2 >= SUBTITLE_REASSIGN_COS_THR:
                                        _sc = 0.5 * (_s1 + _s2)
                                        if _sc > best_score:
                                            best_score = _sc
                                            best_lbl = _cand_lbl
                            if best_lbl is not None:
                                sub_lbl = best_lbl
                            elif g_idx == 0:
                                sub_lbl = tr["speaker_label"]
                            else:
                                sub_split_counter += 1
                                sub_lbl = f"SUB_{sub_split_counter:03d}"
                            next_turns.append(
                                {
                                    "id": str(uuid.uuid4()),
                                    "speaker_label": sub_lbl,
                                    "start_time": round(gs, 3),
                                    "end_time": round(ge, 3),
                                    "duration_seconds": round(ge - gs, 3),
                                    "rms_energy": round(rms_g, 4),
                                    "f0_hz": round(f0_g, 1) if f0_g is not None else None,
                                    "embedding": v1_g,
                                    "embedding_m2": v2_g,
                                    "is_overlap": False,
                                    "intraturn_split": True,
                                }
                            )
                    raw_turns = next_turns

                # Pass B: Sliding-window fallback only on long turns NOT already checked via subtitles
                def _scan_windows_for_turn(s_t: float, e_t: float) -> Tuple[List[Tuple[float, float]], List[float]]:
                    ivs: List[Tuple[float, float]] = []
                    ctrs: List[float] = []
                    cur_t = s_t + INTRATURN_WIN_SEC * 0.5
                    while cur_t <= e_t - INTRATURN_WIN_SEC * 0.5 + 1e-6:
                        ivs.append((max(s_t, cur_t - INTRATURN_WIN_SEC * 0.5), min(e_t, cur_t + INTRATURN_WIN_SEC * 0.5)))
                        ctrs.append(round(cur_t, 3))
                        cur_t += INTRATURN_HOP_SEC
                    return ivs, ctrs

                def _dip_curve(ext_obj: Any, ivs: List[Tuple[float, float]]) -> List[float]:
                    vs = [
                        _extract_embedding_for_clip(ext_obj, mono[int(s * TARGET_SR) : int(e * TARGET_SR)], min_sec=0.35)
                        for s, e in ivs
                    ]
                    out_c: List[float] = []
                    for k in range(len(vs)):
                        li, ri = max(0, k - 2), min(len(vs) - 1, k + 2)
                        if li == ri or vs[li] is None or vs[ri] is None:
                            out_c.append(1.0)
                        else:
                            out_c.append(round(float(np.dot(vs[li], vs[ri])), 3))
                    return out_c

                split_map: Dict[int, float] = {}
                for ti, tr in enumerate(raw_turns):
                    if tr.get("intraturn_split") or tr.get("is_overlap"):
                        continue
                    if ti in handled_by_subs and not sorted_subs:
                        continue
                    if sorted_subs:
                        s0_chk, e0_chk = float(tr["start_time"]), float(tr["end_time"])
                        ov_cnt = sum(
                            1
                            for sub_a, sub_b in sorted_subs
                            if min(e0_chk, sub_b) - max(s0_chk, sub_a) >= 0.35
                        )
                        if ov_cnt >= 2:
                            continue
                    if tr["duration_seconds"] < INTRATURN_MIN_SEC:
                        continue
                    s0, e0 = float(tr["start_time"]), float(tr["end_time"])
                    ivs, ctrs = _scan_windows_for_turn(s0, e0)
                    if len(ivs) < 3:
                        continue
                    c2 = _dip_curve(emb2_ext, ivs)
                    if min(c2) > INTRATURN_CHANGE_COS_THR:
                        continue
                    c1 = _dip_curve(emb_extractor, ivs)
                    best_k, best_w = -1, 2.0
                    for k, sp in enumerate(ctrs):
                        if (sp - s0) < INTRATURN_MIN_SUBTURN_SEC or (e0 - sp) < INTRATURN_MIN_SUBTURN_SEC:
                            continue
                        if c1[k] <= INTRATURN_CHANGE_COS_THR and c2[k] <= INTRATURN_CHANGE_COS_THR:
                            w = max(c1[k], c2[k])
                            if w < best_w:
                                best_w = w
                                best_k = k
                    if best_k >= 0:
                        sp_t = ctrs[best_k]
                        v1l = _extract_embedding_for_clip(emb_extractor, mono[int(s0 * TARGET_SR) : int(sp_t * TARGET_SR)], min_sec=0.45)
                        v1r = _extract_embedding_for_clip(emb_extractor, mono[int(sp_t * TARGET_SR) : int(e0 * TARGET_SR)], min_sec=0.45)
                        if v1l is None or v1r is None or float(np.dot(v1l, v1r)) > INTRATURN_CHANGE_COS_THR:
                            continue
                        v2l = _extract_embedding_for_clip(emb2_ext, mono[int(s0 * TARGET_SR) : int(sp_t * TARGET_SR)], min_sec=0.45)
                        v2r = _extract_embedding_for_clip(emb2_ext, mono[int(sp_t * TARGET_SR) : int(e0 * TARGET_SR)], min_sec=0.45)
                        if v2l is not None and v2r is not None and float(np.dot(v2l, v2r)) <= INTRATURN_CHANGE_COS_THR:
                            split_map[ti] = sp_t

                if split_map:
                    split_turns: List[Dict[str, Any]] = []
                    for idx, tr in enumerate(raw_turns):
                        if idx not in split_map:
                            split_turns.append(tr)
                            continue
                        sp_t = split_map[idx]
                        dual_stats["intraturn_splits"] += 1
                        logger.info("Intra-turn split %.3f-%.3fs at %.3fs", tr["start_time"], tr["end_time"], sp_t)
                        for s_sub, e_sub in ((float(tr["start_time"]), sp_t), (sp_t, float(tr["end_time"]))):
                            clip_sub = mono[max(0, int(s_sub * TARGET_SR)) : min(len(mono), int(e_sub * TARGET_SR))]
                            f0_sub = estimate_f0_hz(clip_sub, TARGET_SR) if len(clip_sub) >= int(0.15 * TARGET_SR) else None
                            rms_sub = float(np.sqrt(np.mean(clip_sub * clip_sub))) if len(clip_sub) > 0 else 0.0
                            split_turns.append(
                                {
                                    "id": str(uuid.uuid4()),
                                    "speaker_label": tr["speaker_label"],
                                    "start_time": round(s_sub, 3),
                                    "end_time": round(e_sub, 3),
                                    "duration_seconds": round(e_sub - s_sub, 3),
                                    "rms_energy": round(rms_sub, 4),
                                    "f0_hz": round(f0_sub, 1) if f0_sub is not None else None,
                                    "embedding": _extract_embedding_for_clip(emb_extractor, clip_sub, min_sec=0.45),
                                    "embedding_m2": _extract_embedding_for_clip(emb2_ext, clip_sub, min_sec=0.45),
                                    "is_overlap": False,
                                    "intraturn_split": True,
                                }
                            )
                    raw_turns = split_turns
            except Exception as exc:
                logger.warning("Single-pass dual-model turn splitting failed safely: %s", exc)
                dual_stats["fallback_reason"] = f"split_error: {exc}"
        if emb2_ext is not None:
            del emb2_ext
        del emb_extractor
        gc.collect()

        # Optional lightweight MIT ECAPA-TDNN Q8 voice gender classification (~15 MB, CPU ONNX)
        # Runs once on non-overlap clips >= 0.40s while mono audio is still in memory.
        gender_model_used = False
        gender_path = Path(model_info.get("gender_model_path") or "")
        if model_info.get("gender_model_ready") and gender_path.is_file():
            try:
                ort = importlib.import_module("onnxruntime")
                g_sess = ort.InferenceSession(str(gender_path), providers=["CPUExecutionProvider"])
                g_in = g_sess.get_inputs()[0].name
                for tr in raw_turns:
                    if tr.get("is_overlap"):
                        continue
                    i0 = max(0, int(tr["start_time"] * TARGET_SR))
                    i1 = min(len(mono), int(tr["end_time"] * TARGET_SR))
                    clip_g = mono[i0:i1]
                    if len(clip_g) < int(0.40 * TARGET_SR):
                        continue
                    logits = g_sess.run(None, {g_in: clip_g.reshape(1, -1).astype(np.float32)})[0][0]
                    ex = np.exp(logits - np.max(logits))
                    probs = ex / np.sum(ex)
                    tr["gender_p_female"] = round(float(probs[1]), 4)
                del g_sess
                gc.collect()
                gender_model_used = True
            except Exception as exc:
                logger.warning("ECAPA-TDNN Q8 gender classifier skipped safely (falling back to F0): %s", exc)
        dual_stats["gender_model_used"] = gender_model_used

        del mono
        gc.collect()

        for i in range(len(raw_turns)):
            for j in range(i + 1, len(raw_turns)):
                if raw_turns[j]["start_time"] >= raw_turns[i]["end_time"]:
                    break
                if raw_turns[i]["speaker_label"] != raw_turns[j]["speaker_label"]:
                    ov = min(raw_turns[i]["end_time"], raw_turns[j]["end_time"]) - max(
                        raw_turns[i]["start_time"], raw_turns[j]["start_time"]
                    )
                    if ov >= 0.15:
                        raw_turns[i]["is_overlap"] = True
                        raw_turns[j]["is_overlap"] = True

        anchor_embs_by_label: Dict[str, List[np.ndarray]] = defaultdict(list)
        all_embs_by_label: Dict[str, List[np.ndarray]] = defaultdict(list)
        for tr in raw_turns:
            lbl = tr["speaker_label"]
            f0_list = f0_by_label.get(lbl, [])
            is_scream_outlier = _is_f0_scream_or_outlier(tr["f0_hz"], f0_list)
            q = _anchor_quality_score(tr["duration_seconds"], tr["rms_energy"], tr["f0_hz"] is not None, tr["is_overlap"])
            is_anchor = (
                tr["embedding"] is not None
                and tr["duration_seconds"] >= ANCHOR_MIN_DURATION_SEC
                and tr["rms_energy"] >= ANCHOR_MIN_RMS
                and not tr["is_overlap"]
                and not is_scream_outlier
            )
            tr["quality_score"] = q
            tr["is_anchor"] = is_anchor
            tr["is_f0_outlier"] = is_scream_outlier
            if tr["embedding"] is not None:
                all_embs_by_label[lbl].append(tr["embedding"])
                if is_anchor:
                    anchor_embs_by_label[lbl].append(tr["embedding"])

        # Stage-2 consolidation: merge over-split copies of the same speaker & absorb micro noise fragments
        consolidate_stats = _consolidate_over_split_clusters(raw_turns)
        # Stage-3 Conservative Dual-Model Auditor (runs only when WeSpeaker M2 succeeded)
        if dual_stats["enabled"]:
            try:
                aud_stats = _audit_and_recluster_dual_model(raw_turns)
                dual_stats.update(aud_stats)
                # Keep split sub-turns that are clearly different separated from their parent cluster
                if aud_stats["auditor_splits"] > 0 or aud_stats["auditor_reassigned"] > 0:
                    # Recompute clean label ordering by descending speech duration
                    dur_by_lbl: Dict[str, float] = defaultdict(float)
                    for tr in raw_turns:
                        dur_by_lbl[tr["speaker_label"]] += float(tr["duration_seconds"])
                    ordered_lbls = [k for k, _ in sorted(dur_by_lbl.items(), key=lambda kv: (-kv[1], kv[0]))]
                    remap = {old_l: f"SPEAKER_{idx:02d}" for idx, old_l in enumerate(ordered_lbls)}
                    for tr in raw_turns:
                        tr["speaker_label"] = remap[tr["speaker_label"]]
            except Exception as exc:
                logger.warning("Dual-model auditor skipped safely: %s", exc)
                dual_stats["fallback_reason"] = f"auditor_error: {exc}"
        if consolidate_stats["merges"] > 0 or consolidate_stats["absorbs"] > 0 or dual_stats.get("auditor_splits", 0) > 0 or dual_stats.get("auditor_reassigned", 0) > 0:
            anchor_embs_by_label = defaultdict(list)
            all_embs_by_label = defaultdict(list)
            for tr in raw_turns:
                if tr["embedding"] is not None:
                    lbl = tr["speaker_label"]
                    all_embs_by_label[lbl].append(tr["embedding"])
                    if tr.get("is_anchor"):
                        anchor_embs_by_label[lbl].append(tr["embedding"])

        match_banks: Dict[str, List[np.ndarray]] = {}
        for lbl in set(t["speaker_label"] for t in raw_turns):
            if anchor_embs_by_label.get(lbl):
                match_banks[lbl] = anchor_embs_by_label[lbl][:12]
            elif all_embs_by_label.get(lbl):
                match_banks[lbl] = all_embs_by_label[lbl][:6]
            else:
                match_banks[lbl] = []

        if progress_cb:
            progress_cb(85.0, "Đang khớp danh tính UUID ổn định & tính độ tin cậy...")

        matched_uuids, matched_sims = _match_clusters_to_existing_uuids(
            match_banks, existing_anchor_embeddings or {}
        )

        label_to_uuid: Dict[str, str] = {}
        speakers_out: List[Dict[str, Any]] = []
        centroids_by_label: Dict[str, np.ndarray] = {}
        labels_sorted = sorted(set(t["speaker_label"] for t in raw_turns))

        for lbl in labels_sorted:
            embs = anchor_embs_by_label.get(lbl) or all_embs_by_label.get(lbl) or []
            cohesion = 0.0
            if embs:
                mat = np.vstack(embs)
                cent = mat.mean(axis=0)
                cent /= float(np.linalg.norm(cent) + 1e-8)
                centroids_by_label[lbl] = cent
                cohesion = round(float(np.mean(mat @ cent)), 3)

            spk_turns = [t for t in raw_turns if t["speaker_label"] == lbl]
            tot_sec = round(sum(t["duration_seconds"] for t in spk_turns), 2)
            f0s = [t["f0_hz"] for t in spk_turns if t["f0_hz"] is not None]
            f0_med = round(float(np.median(f0s)), 1) if f0s else None
            # Single gender source: when ECAPA-TDNN Q8 ran and produced predictions for this speaker,
            # use ONLY ECAPA-TDNN Q8 (never mix with raw F0). Fall back to F0 only if model is absent/failed.
            g_probs = [float(t["gender_p_female"]) for t in spk_turns if t.get("gender_p_female") is not None]
            _, pitch_band, f0_v_conf = estimate_vocal_group(f0_med)
            if gender_model_used and g_probs:
                g_med = float(np.median(g_probs))
                if g_med >= 0.50:
                    v_group = "female_like"
                    v_conf = round(g_med, 3)
                else:
                    v_group = "male_like"
                    v_conf = round(1.0 - g_med, 3)
            else:
                v_group, pitch_band, v_conf = estimate_vocal_group(f0_med)

            spk_uuid = matched_uuids.get(lbl) or str(uuid.uuid4())
            label_to_uuid[lbl] = spk_uuid
            is_reused = lbl in matched_uuids
            spk_conf = round(max(0.2, min(0.98, 0.60 * cohesion + 0.40 * min(1.0, tot_sec / 6.0))), 3) if embs else 0.30
            aud_flagged = any(t.get("auditor_flagged") for t in spk_turns)
            status = "auto_accepted" if (cohesion >= 0.55 and len(spk_turns) >= 1 and tot_sec >= 0.8 and not aud_flagged) else "needs_review"

            speakers_out.append(
                {
                    "speaker_uuid": spk_uuid,
                    "speaker_key": lbl,
                    "reused_existing_uuid": is_reused,
                    "rerun_match_similarity": matched_sims.get(lbl),
                    "turn_count": len(spk_turns),
                    "total_speech_seconds": tot_sec,
                    "embedding_cohesion": cohesion,
                    "confidence": spk_conf,
                    "f0_median_hz": f0_med,
                    "pitch_band": pitch_band,
                    "vocal_group": v_group,
                    "vocal_group_confidence": v_conf,
                    "status": status,
                }
            )

        segments_out: List[Dict[str, Any]] = []
        embeddings_out: List[Dict[str, Any]] = []
        ambiguous_turns = 0

        for tr in raw_turns:
            lbl = tr["speaker_label"]
            cent = centroids_by_label.get(lbl)
            sim_to_cent = float(np.dot(tr["embedding"], cent)) if (tr["embedding"] is not None and cent is not None) else 0.45
            dur_factor = min(1.0, tr["duration_seconds"] / 1.2)
            turn_conf = round(max(0.10, min(0.98, 0.70 * max(0.0, sim_to_cent) + 0.30 * dur_factor)), 3)
            if tr["is_overlap"]:
                turn_conf = round(min(turn_conf, 0.48), 3)

            is_ambig = (
                tr["duration_seconds"] < 0.30 and tr["rms_energy"] < 0.012
            ) or (tr["is_overlap"] and turn_conf < 0.38) or (
                turn_conf < (0.22 if tr["duration_seconds"] >= 0.38 else 0.30)
            )

            assigned_uuid: Optional[str] = None if is_ambig else label_to_uuid[lbl]
            assigned_label: Optional[str] = None if is_ambig else lbl
            turn_status = (
                "ambiguous"
                if is_ambig
                else (
                    "needs_review"
                    if (tr["is_overlap"] or tr["is_f0_outlier"] or turn_conf < AMBIGUOUS_TURN_CONF_MIN)
                    else "auto_accepted"
                )
            )
            if is_ambig:
                ambiguous_turns += 1

            emb_id: Optional[str] = None
            if tr["embedding"] is not None and assigned_uuid is not None:
                emb_id = str(uuid.uuid4())
                embeddings_out.append(
                    {
                        "id": emb_id,
                        "speaker_uuid": assigned_uuid,
                        "segment_id": tr["id"],
                        "start_time": tr["start_time"],
                        "end_time": tr["end_time"],
                        "duration_seconds": tr["duration_seconds"],
                        "rms_energy": tr["rms_energy"],
                        "quality_score": tr["quality_score"],
                        "is_anchor": bool(tr["is_anchor"]),
                        "embedding_blob": serialize_embedding(tr["embedding"]),
                        "embedding_dim": int(len(tr["embedding"])),
                    }
                )

            segments_out.append(
                {
                    "id": tr["id"],
                    "speaker_uuid": assigned_uuid,
                    "speaker_id": assigned_label,
                    "start_time": tr["start_time"],
                    "end_time": tr["end_time"],
                    "duration_seconds": tr["duration_seconds"],
                    "confidence": turn_conf,
                    "embedding_id": emb_id,
                    "rms_energy": tr["rms_energy"],
                    "f0_hz": tr["f0_hz"],
                    "is_anchor": bool(tr["is_anchor"]),
                    "is_overlap": bool(tr["is_overlap"]),
                    "status": turn_status,
                }
            )

        kept_emb_ids: set[str] = set()
        embs_by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for em in embeddings_out:
            embs_by_spk[em["speaker_uuid"]].append(em)
        trimmed_embeddings: List[Dict[str, Any]] = []
        for _spk_uuid, elist in embs_by_spk.items():
            elist.sort(key=lambda x: (1 if x["is_anchor"] else 0, x["quality_score"], x["duration_seconds"]), reverse=True)
            chosen = elist[:24]
            trimmed_embeddings.extend(chosen)
            for c in chosen:
                kept_emb_ids.add(c["id"])
        for s in segments_out:
            if s["embedding_id"] and s["embedding_id"] not in kept_emb_ids:
                s["embedding_id"] = None

        return {
            "engine": "sherpa_onnx_pyannote_seg3_campplus_zh_en",
            "duration_seconds": duration_sec,
            "cluster_threshold": float(cluster_threshold),
            "speakers": speakers_out,
            "segments": segments_out,
            "embeddings": trimmed_embeddings,
            "stats": {
                "speakers_found": len(speakers_out),
                "reused_uuids": len(matched_uuids),
                "turns_total": len(segments_out),
                "ambiguous_turns": ambiguous_turns,
                "overlap_turns": sum(1 for s in segments_out if s["is_overlap"]),
                "anchor_embeddings": sum(1 for e in trimmed_embeddings if e["is_anchor"]),
                "embeddings_stored": len(trimmed_embeddings),
                "dual_model": dual_stats,
            },
        }
    finally:
        tmp_wav.unlink(missing_ok=True)


def map_turns_to_subtitles(
    turns: List[Dict[str, Any]],
    subtitle_cues: List[Dict[str, Any]],
    *,
    min_assign_confidence: float = AMBIGUOUS_TURN_CONF_MIN,
    nearest_gap_max_sec: float = 0.55,
) -> List[Dict[str, Any]]:
    """Map diarized audio turns to subtitle cues strictly by timestamp.

    - Supports 1 subtitle <-> many audio turns and 1 audio turn <-> many subtitles.
    - NEVER alters subtitle text or timestamps.
    - Leaves low-confidence/unmatched cues as speaker_uuid=None, status='ambiguous'.
    """
    mappings: List[Dict[str, Any]] = []
    for cue in subtitle_cues:
        cs = float(cue["start_seconds"])
        ce = float(cue["end_seconds"])
        dur_c = max(0.05, ce - cs)

        ov_by_uuid: Dict[str, float] = defaultdict(float)
        turn_by_uuid: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        speaker_label_by_uuid: Dict[str, str] = {}
        any_overlap = False

        for tr in turns:
            ov = max(0.0, min(ce, float(tr["end_time"])) - max(cs, float(tr["start_time"])))
            if ov <= 0.0:
                continue
            if tr.get("is_overlap"):
                any_overlap = True
            suuid = tr.get("speaker_uuid")
            if not suuid:
                continue
            ov_by_uuid[suuid] += ov
            speaker_label_by_uuid[suuid] = tr.get("speaker_id") or ""
            prev = turn_by_uuid.get(suuid)
            if prev is None or ov > prev[0]:
                turn_by_uuid[suuid] = (ov, tr)

        nearest_fallback = False
        if not ov_by_uuid:
            eff_gap_max = max(nearest_gap_max_sec, 0.85) if dur_c <= 1.25 else nearest_gap_max_sec
            best_t = None
            best_gap = 999.0
            for tr in turns:
                if not tr.get("speaker_uuid"):
                    continue
                gap = max(0.0, float(tr["start_time"]) - ce, cs - float(tr["end_time"]))
                if gap < best_gap:
                    best_gap = gap
                    best_t = tr
            if best_t is not None and best_gap <= eff_gap_max:
                suuid = best_t["speaker_uuid"]
                ov_by_uuid[suuid] = 0.01
                turn_by_uuid[suuid] = (0.01, best_t)
                speaker_label_by_uuid[suuid] = best_t.get("speaker_id") or ""
                nearest_fallback = True

        if not ov_by_uuid:
            mappings.append(
                {
                    "subtitle_segment_id": cue["id"],
                    "speaker_uuid": None,
                    "speaker_id": None,
                    "diarization_turn_id": None,
                    "confidence": 0.0,
                    "status": "ambiguous",
                    "multi_speaker_overlap": any_overlap,
                }
            )
            continue

        ranked = sorted(ov_by_uuid.items(), key=lambda x: x[1], reverse=True)
        best_uuid, best_ov = ranked[0]
        second_ov = ranked[1][1] if len(ranked) > 1 else 0.0
        multi_spk = len(ranked) > 1 or any_overlap
        ov_ratio = min(1.0, best_ov / dur_c) if not nearest_fallback else 0.35
        margin = (best_ov - second_ov) / max(0.05, best_ov + second_ov)
        best_turn = turn_by_uuid[best_uuid][1]
        turn_conf = float(best_turn.get("confidence", 0.5))
        conf = round(max(0.05, min(0.98, 0.45 * ov_ratio + 0.30 * margin + 0.25 * turn_conf)), 3)

        # Tie-breaker for boundary-spanning cues (e.g. tail of speaker A + main line of speaker B):
        # check which speaker dominates the center 60% of the cue before falling back to ambiguous.
        center_winner = False
        if len(ranked) > 1 and margin < 0.18:
            mid_s = cs + 0.20 * dur_c
            mid_e = ce - 0.20 * dur_c
            mid_ov: Dict[str, float] = defaultdict(float)
            for tr in turns:
                su = tr.get("speaker_uuid")
                if not su:
                    continue
                mov = max(0.0, min(mid_e, float(tr["end_time"])) - max(mid_s, float(tr["start_time"])))
                if mov > 0.0:
                    mid_ov[su] += mov
            if mid_ov:
                m_ranked = sorted(mid_ov.items(), key=lambda x: x[1], reverse=True)
                m_tot = sum(mid_ov.values()) or 1.0
                if m_ranked[0][1] / m_tot >= 0.65:
                    best_uuid = m_ranked[0][0]
                    best_turn = turn_by_uuid[best_uuid][1]
                    center_winner = True

        if (conf < min_assign_confidence and not center_winner) or (len(ranked) > 1 and margin < 0.18 and not center_winner):
            mappings.append(
                {
                    "subtitle_segment_id": cue["id"],
                    "speaker_uuid": None,
                    "speaker_id": None,
                    "diarization_turn_id": best_turn["id"],
                    "confidence": conf,
                    "status": "ambiguous",
                    "multi_speaker_overlap": multi_spk,
                }
            )
        else:
            status = "auto_accepted" if (conf >= 0.65 and not multi_spk and not nearest_fallback) else "needs_review"
            mappings.append(
                {
                    "subtitle_segment_id": cue["id"],
                    "speaker_uuid": best_uuid,
                    "speaker_id": speaker_label_by_uuid.get(best_uuid),
                    "diarization_turn_id": best_turn["id"],
                    "confidence": conf,
                    "status": status,
                    "multi_speaker_overlap": multi_spk,
                }
            )
    return mappings
