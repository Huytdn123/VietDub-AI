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
TARGET_SR = 16000

SPEAKER_MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    SEG_MODEL_NAME: {
        "url": "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.int8.onnx",
        "sha256": "d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d",
        "expected_bytes": 1540506,
        "license": "MIT",
    },
    EMB_MODEL_NAME: {
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
        "sha256": "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
        "expected_bytes": 28281165,
        "license": "Apache-2.0",
    },
}

# Thresholds grounded in real multi-video validation (ae33 drama + Nhac singing)
DEFAULT_CLUSTER_THRESHOLD = 0.78
# Stage-2 post-clustering consolidation merges over-split copies of the same speaker
# caused by emotion/shouting/distance while keeping distinct speakers safely separated.
CONSOLIDATE_MERGE_SIM = 0.65
CONSOLIDATE_TOP3_MIN_SIM = 0.55
CONSOLIDATE_MAX_F0_RATIO = 1.65
CONSOLIDATE_MICRO_MAX_TURNS = 3
CONSOLIDATE_MICRO_MAX_SEC = 7.0
CONSOLIDATE_MICRO_SIM = 0.52
CONSOLIDATE_MICRO_MAX_F0_RATIO = 1.55
AMBIGUOUS_TURN_CONF_MIN = 0.42
ANCHOR_MIN_DURATION_SEC = 0.80
ANCHOR_MIN_RMS = 0.015
RERUN_MATCH_MIN_SIM = 0.76
RERUN_MATCH_MIN_MARGIN = 0.06


def check_speaker_models() -> Dict[str, Any]:
    """Verify required local diarization ONNX models exist and are readable."""
    models_dir = get_settings().speaker_models_dir
    seg_path = models_dir / SEG_MODEL_NAME
    emb_path = models_dir / EMB_MODEL_NAME
    missing: List[str] = []
    if not seg_path.is_file() or seg_path.stat().st_size < 100_000:
        missing.append(SEG_MODEL_NAME)
    if not emb_path.is_file() or emb_path.stat().st_size < 1_000_000:
        missing.append(EMB_MODEL_NAME)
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
        "missing_models": missing,
        "dependencies_ok": deps_ok,
        "dependency_error": dep_error,
        "seg_size_mb": round(seg_path.stat().st_size / (1024 * 1024), 2) if seg_path.is_file() else 0.0,
        "emb_size_mb": round(emb_path.stat().st_size / (1024 * 1024), 2) if emb_path.is_file() else 0.0,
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
        pk = int(np.argmax(sub))
        if float(sub[pk]) >= 0.38:
            f0s.append(float(sr) / float(lo + pk))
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


def run_audio_diarization(
    *,
    source_audio_path: Path,
    audio_stream_index: Optional[int] = None,
    existing_anchor_embeddings: Optional[Dict[str, List[np.ndarray]]] = None,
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

        del emb_extractor, mono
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
        if consolidate_stats["merges"] > 0 or consolidate_stats["absorbs"] > 0:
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
            v_group, pitch_band, v_conf = estimate_vocal_group(f0_med)

            spk_uuid = matched_uuids.get(lbl) or str(uuid.uuid4())
            label_to_uuid[lbl] = spk_uuid
            is_reused = lbl in matched_uuids
            spk_conf = round(max(0.2, min(0.98, 0.60 * cohesion + 0.40 * min(1.0, tot_sec / 6.0))), 3) if embs else 0.30
            status = "auto_accepted" if (cohesion >= 0.55 and len(spk_turns) >= 1 and tot_sec >= 0.8) else "needs_review"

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
            ) or (tr["is_overlap"] and turn_conf < 0.40) or (turn_conf < 0.30)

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
            best_t = None
            best_gap = 999.0
            for tr in turns:
                if not tr.get("speaker_uuid"):
                    continue
                gap = max(0.0, float(tr["start_time"]) - ce, cs - float(tr["end_time"]))
                if gap < best_gap:
                    best_gap = gap
                    best_t = tr
            if best_t is not None and best_gap <= nearest_gap_max_sec:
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

        if conf < min_assign_confidence or (len(ranked) > 1 and margin < 0.18):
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
