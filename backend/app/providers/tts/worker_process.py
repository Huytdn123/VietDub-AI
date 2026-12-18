"""Isolated Local TTS Worker HTTP server running inside backend/.venv_tts.

Design goals:
- Stdlib-only web server so backend/.venv_tts needs zero FastAPI/Uvicorn/Gradio deps.
- Bound strictly to 127.0.0.1:0 (ephemeral port), authenticated via a per-session Bearer
  token read once from stdin (never exposed on CLI argv or environment variables).
- Enforces single model loaded in RAM at a time; loads on demand and unloads cleanly.
- Bounded CPU thread pool (intra_op_num_threads configured by resource profile).
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import gc
import hmac
import importlib
import json
import math
import os
import sys
import threading
import time
import wave
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def _user_idle_seconds() -> float:
    if os.name != "nt":
        return 999.0
    try:
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            tick = ctypes.windll.kernel32.GetTickCount()
            return ((tick - lii.dwTime) & 0xFFFFFFFF) / 1000.0
    except Exception:
        pass
    return 999.0


@contextmanager
def _adaptive_worker_thread_priority():
    """
    Keep UVR/TTS responsive on Windows laptops:
    - Idle (>= 2s): BELOW_NORMAL (-1), zero sleep.
    - Active (< 2s): LOWEST (-2) + brief yield so UI/Snipping Tool preempt immediately.
    """
    if os.name != "nt":
        yield False
        return
    user_active = _user_idle_seconds() < 2.0
    target_prio = -2 if user_active else -1
    k32 = None
    h_thread = None
    prev_prio = None
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = wintypes.HANDLE
        k32.GetThreadPriority.argtypes = [wintypes.HANDLE]
        k32.GetThreadPriority.restype = ctypes.c_int
        k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
        k32.SetThreadPriority.restype = wintypes.BOOL
        h_thread = k32.GetCurrentThread()
        prev_prio = k32.GetThreadPriority(h_thread)
        k32.SetThreadPriority(h_thread, target_prio)
    except Exception:
        prev_prio = None
    try:
        yield user_active
    finally:
        if k32 is not None and h_thread is not None and prev_prio is not None and prev_prio != 0x7FFFFFFF:
            try:
                k32.SetThreadPriority(h_thread, prev_prio)
            except Exception:
                pass


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


def _process_memory_mb() -> Dict[str, float]:
    if os.name != "nt":
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0}
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    h = k32.GetCurrentProcess()
    if k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
        return {
            "rss_mb": round(pmc.WorkingSetSize / (1024 * 1024), 1),
            "peak_rss_mb": round(pmc.PeakWorkingSetSize / (1024 * 1024), 1),
        }
    return {"rss_mb": 0.0, "peak_rss_mb": 0.0}


def _process_cpu_seconds() -> float:
    if os.name != "nt":
        return time.process_time()
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
        ctypes.POINTER(_FILETIME),
    ]
    k32.GetProcessTimes.restype = wintypes.BOOL
    c_t, e_t, k_t, u_t = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
    if k32.GetProcessTimes(k32.GetCurrentProcess(), ctypes.byref(c_t), ctypes.byref(e_t), ctypes.byref(k_t), ctypes.byref(u_t)):
        k = (k_t.dwHighDateTime << 32) | k_t.dwLowDateTime
        u = (u_t.dwHighDateTime << 32) | u_t.dwLowDateTime
        return (k + u) / 10_000_000.0
    return time.process_time()


def _probe_wav(path: Path) -> Dict[str, Any]:
    with wave.open(str(path), "rb") as wf:
        sr = int(wf.getframerate())
        ch = int(wf.getnchannels())
        frames = int(wf.getnframes())
        dur = round(frames / max(1, sr), 4)
        return {"sample_rate": sr, "channels": ch, "duration_seconds": dur}


_UVR_MODEL_REPO = "seanghay/uvr_models"
_UVR_MODEL_FILENAME = "UVR-MDX-NET-Inst_HQ_3.onnx"


def _resolve_uvr_model_path(models_cache_dir: str) -> Path:
    cache_root = Path(models_cache_dir) if models_cache_dir else Path("storage/tts_models")
    for cand_dir in (cache_root / "uvr_cache", cache_root.parent / "uvr_cache"):
        cand = cand_dir / _UVR_MODEL_FILENAME
        if cand.is_file() and cand.stat().st_size > 10_000_000:
            return cand

    uvr_dir = cache_root / "uvr_cache"
    uvr_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    hf_hub_download = importlib.import_module("huggingface_hub").hf_hub_download
    downloaded = hf_hub_download(
        repo_id=_UVR_MODEL_REPO,
        filename=_UVR_MODEL_FILENAME,
        local_dir=str(uvr_dir),
    )
    return Path(downloaded)


def _uvr_separate_audio(
    input_wav: Path,
    instrumental_out: Path,
    vocals_out: Path,
    *,
    models_cache_dir: str,
    threads: int = 4,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Torch-free CPU MDX-NET stem separation via ONNX Runtime (strictly offline if cached)."""
    np = importlib.import_module("numpy")
    sf = importlib.import_module("soundfile")
    ort = importlib.import_module("onnxruntime")

    audio_raw, sr = sf.read(str(input_wav), dtype="float32", always_2d=True)
    if audio_raw.shape[1] == 1:
        audio_raw = np.repeat(audio_raw, 2, axis=1)
    elif audio_raw.shape[1] > 2:
        audio_raw = audio_raw[:, :2]

    audio_2ch = np.ascontiguousarray(audio_raw.T, dtype=np.float32)  # (2, N)
    orig_samples = int(audio_2ch.shape[1])
    if orig_samples == 0:
        raise ValueError("File audio đầu vào rỗng.")

    if int(sr) != 44100:
        scipy_signal = importlib.import_module("scipy.signal")
        g = math.gcd(44100, int(sr))
        audio_2ch = scipy_signal.resample_poly(audio_2ch, 44100 // g, int(sr) // g, axis=1).astype(np.float32)
        sr = 44100
        orig_samples = int(audio_2ch.shape[1])

    model_path = _resolve_uvr_model_path(models_cache_dir)
    n_fft = 6144
    hop = 1024
    dim_f = 3072
    dim_t = 256
    compensate = 1.035
    chunk_size = hop * (dim_t - 1)  # 261120
    trim = n_fft // 2  # 3072
    gen_size = chunk_size - 2 * trim  # 254976
    win = np.hanning(n_fft).astype(np.float32)
    win_sq = win * win
    seg_pad = n_fft // 2

    n_chunks = max(1, (orig_samples + gen_size - 1) // gen_size)
    target_total = trim + n_chunks * gen_size + trim
    pad_right = max(0, target_total - (trim + orig_samples))
    padded = np.pad(audio_2ch, ((0, 0), (trim, pad_right)), mode="constant")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, min(8, int(threads)))
    sess_opts.inter_op_num_threads = 1
    try:
        sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    except Exception:
        pass
    sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    try:
        inst_parts: List[Any] = []
        wsum_template = np.zeros(chunk_size + 2 * seg_pad, dtype=np.float32)
        for fi in range(dim_t):
            s = fi * hop
            wsum_template[s : s + n_fft] += win_sq
        valid_wsum = wsum_template > 1e-8

        for ci in range(n_chunks):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Đã hủy tách nhạc nền & giọng gốc.")
            offset = ci * gen_size
            chunk = padded[:, offset : offset + chunk_size]
            seg = np.pad(chunk, ((0, 0), (seg_pad, seg_pad)), mode="constant")
            frames = np.lib.stride_tricks.sliding_window_view(seg, n_fft, axis=1)[:, ::hop, :]
            spec = np.fft.rfft(frames * win, axis=-1)[:, :, :dim_f]
            spec_t = np.transpose(spec, (0, 2, 1))
            inp = np.concatenate([spec_t.real, spec_t.imag], axis=0)[None].astype(np.float32)

            with _adaptive_worker_thread_priority() as user_active:
                out = sess.run(None, {input_name: inp})[0][0]
            if user_active:
                time.sleep(0.015)
            comp = out[0:2] + 1j * out[2:4]
            full_spec = np.zeros((2, n_fft // 2 + 1, dim_t), dtype=np.complex64)
            full_spec[:, :dim_f, :] = comp * compensate
            rec_frames = np.fft.irfft(np.transpose(full_spec, (0, 2, 1)), n=n_fft, axis=-1)

            weighted = rec_frames * win
            y = np.zeros(seg.shape, dtype=np.float32)
            for fi in range(dim_t):
                s = fi * hop
                y[:, s : s + n_fft] += weighted[:, fi, :]
            y[:, valid_wsum] /= wsum_template[valid_wsum]

            inst_chunk = y[:, seg_pad:-seg_pad]
            inst_parts.append(inst_chunk[:, trim : chunk_size - trim])

        inst_2ch = np.concatenate(inst_parts, axis=1)[:, :orig_samples]
        voc_2ch = audio_2ch - inst_2ch
        inst_2ch = np.clip(inst_2ch, -1.0, 1.0)
        voc_2ch = np.clip(voc_2ch, -1.0, 1.0)

        instrumental_out.parent.mkdir(parents=True, exist_ok=True)
        vocals_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_inst = instrumental_out.with_suffix(".tmp.wav")
        tmp_voc = vocals_out.with_suffix(".tmp.wav")
        sf.write(str(tmp_inst), inst_2ch.T, sr, subtype="PCM_16")
        sf.write(str(tmp_voc), voc_2ch.T, sr, subtype="PCM_16")
        os.replace(str(tmp_inst), str(instrumental_out))
        os.replace(str(tmp_voc), str(vocals_out))

        return {
            "ok": True,
            "instrumental_path": str(instrumental_out),
            "vocals_path": str(vocals_out),
            "sample_rate": sr,
            "channels": 2,
            "duration_seconds": round(orig_samples / float(sr), 3),
            "rms_instrumental": round(float(np.sqrt(np.mean(inst_2ch * inst_2ch))), 5),
            "rms_vocals": round(float(np.sqrt(np.mean(voc_2ch * voc_2ch))), 5),
            "model_id": "uvr-mdx-net-inst-hq-3",
        }
    finally:
        try:
            del sess
        except Exception:
            pass
        gc.collect()


class _EngineHolder:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.loaded_engine: Optional[str] = None
        self.loaded_precision: str = "int8"
        self.loaded_threads: int = 4
        self.instance: Any = None
        self.state: str = "READY"
        self.loading_progress: float = 0.0
        self.loading_message: str = ""
        self.last_error: Optional[str] = None
        self.active_task_id: Optional[str] = None
        self._last_cpu_s = _process_cpu_seconds()
        self._last_wall_s = time.perf_counter()
        self._cpu_count = os.cpu_count() or 1

    def sample_cpu_pct(self) -> float:
        now_w = time.perf_counter()
        now_c = _process_cpu_seconds()
        dw = max(0.05, now_w - self._last_wall_s)
        dc = max(0.0, now_c - self._last_cpu_s)
        self._last_wall_s = now_w
        self._last_cpu_s = now_c
        return round(min(100.0, (dc / dw) * (100.0 / self._cpu_count)), 1)

    def unload_locked(self) -> None:
        if self.instance is not None:
            close_fn = getattr(self.instance, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        self.instance = None
        self.loaded_engine = None
        self.loading_progress = 0.0
        self.loading_message = ""
        gc.collect()

    def ensure_loaded(self, engine_id: str, precision: str, threads: int, models_cache_dir: str) -> Any:
        norm_prec = precision or "int8"
        if (
            self.instance is not None
            and self.loaded_engine == engine_id
            and self.loaded_precision == norm_prec
            and self.loaded_threads == int(threads)
        ):
            return self.instance

        # Enforce strictly 1 TTS model in RAM at any time
        self.unload_locked()
        self.state = "LOADING_MODEL"
        self.loading_progress = 15.0
        self.loading_message = f"Đang tải model {engine_id} ({norm_prec}) lên CPU..."
        self.last_error = None
        os.environ["OMP_NUM_THREADS"] = str(max(1, int(threads)))
        if models_cache_dir:
            hf_dir = Path(models_cache_dir)
            hf_dir.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(hf_dir)

        try:
            if engine_id == "vieneu":
                # Imported dynamically so IDEs using backend/.venv do not flag .venv_tts-only packages
                vieneu_cls = importlib.import_module("vieneu").Vieneu

                self.loading_progress = 40.0
                self.instance = vieneu_cls(
                    mode="v3turbo",
                    backend="onnx",
                    precision=norm_prec,
                    threads=max(1, int(threads)),
                )
                self.loaded_engine = "vieneu"
                self.loaded_precision = norm_prec
                self.loaded_threads = int(threads)
            else:
                raise ValueError(f"Unsupported engine_id: {engine_id}")

            self.loading_progress = 100.0
            self.loading_message = f"Đã sẵn sàng model {self.loaded_engine} ({self.loaded_precision})."
            self.state = "READY"
            return self.instance
        except Exception as exc:
            self.unload_locked()
            self.state = "ERROR"
            self.last_error = str(exc)
            raise

    def status_dict(self) -> Dict[str, Any]:
        mem = _process_memory_mb()
        return {
            "pid": os.getpid(),
            "state": self.state,
            "loaded_engine": self.loaded_engine,
            "loaded_precision": self.loaded_precision if self.loaded_engine else None,
            "loaded_threads": self.loaded_threads,
            "loading_progress": self.loading_progress,
            "loading_message": self.loading_message,
            "active_task_id": self.active_task_id,
            "rss_mb": mem["rss_mb"],
            "peak_rss_mb": mem["peak_rss_mb"],
            "cpu_percent": self.sample_cpu_pct(),
            "last_error": self.last_error,
        }


def _build_handler(holder: _EngineHolder, auth_token: str, server_ref: Dict[str, Any]):
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _authorized(self) -> bool:
            header = self.headers.get("Authorization", "")
            expected = f"Bearer {auth_token}"
            return hmac.compare_digest(header, expected)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8")) if raw else {}

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            if self.path in ("/health", "/status"):
                self._send_json(200, {"ok": True, **holder.status_dict()})
                return
            self._send_json(404, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "Unauthorized"})
                return
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/cancel":
                holder.cancel_event.set()
                self._send_json(200, {"ok": True, "cancelled": True})
                return

            if self.path == "/shutdown":
                holder.cancel_event.set()
                with holder.lock:
                    holder.unload_locked()
                self._send_json(200, {"ok": True, "shutting_down": True})
                threading.Thread(target=lambda: server_ref["srv"].shutdown(), daemon=True).start()
                return

            if self.path == "/unload":
                with holder.lock:
                    holder.unload_locked()
                    holder.state = "READY"
                self._send_json(200, {"ok": True, **holder.status_dict()})
                return

            if self.path == "/load":
                engine_id = str(body.get("engine_id") or "vieneu")
                precision = str(body.get("precision") or ("int8" if engine_id == "vieneu" else "fp32"))
                threads = int(body.get("threads") or 4)
                cache_dir = str(body.get("models_cache_dir") or "")
                with holder.lock:
                    try:
                        holder.ensure_loaded(engine_id, precision, threads, cache_dir)
                        self._send_json(200, {"ok": True, **holder.status_dict()})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc), **holder.status_dict()})
                return

            if self.path == "/list_voices":
                engine_id = str(body.get("engine_id") or "vieneu")
                precision = str(body.get("precision") or ("int8" if engine_id == "vieneu" else "fp32"))
                threads = int(body.get("threads") or 4)
                cache_dir = str(body.get("models_cache_dir") or "")
                with holder.lock:
                    try:
                        inst = holder.ensure_loaded(engine_id, precision, threads, cache_dir)
                        voices: List[Dict[str, Any]] = []
                        if engine_id == "vieneu":
                            for label, name in inst.list_preset_voices():
                                info = inst.get_preset_voice(name)
                                voices.append({
                                    "voice_id": name,
                                    "display_name": name,
                                    "label": label,
                                    "gender": info.get("gender"),
                                    "accent": info.get("region"),
                                    "style_tag": info.get("style"),
                                    "description": info.get("description") or "",
                                    "featured_rank": info.get("featured"),
                                    "language": "vi",
                                })
                        self._send_json(200, {"ok": True, "voices": voices})
                    except Exception as exc:
                        self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/clone_voice":
                engine_id = str(body.get("engine_id") or "vieneu")
                precision = str(body.get("precision") or "int8")
                threads = int(body.get("threads") or 4)
                cache_dir = str(body.get("models_cache_dir") or "")
                ref_audio = Path(str(body.get("reference_audio_path") or ""))
                latent_out = Path(str(body.get("latent_output_path") or ""))
                denoise = bool(body.get("denoise", True))

                if engine_id != "vieneu":
                    self._send_json(400, {"ok": False, "error": f"Engine '{engine_id}' không hỗ trợ clone giọng cục bộ từ file WAV."})
                    return
                if not ref_audio.is_file():
                    self._send_json(400, {"ok": False, "error": f"Không tìm thấy file tham chiếu: {ref_audio}"})
                    return

                with holder.lock:
                    holder.state = "BUSY"
                    try:
                        inst = holder.ensure_loaded("vieneu", precision, threads, cache_dir)
                        holder.state = "BUSY"
                        spk_emb, ref_codes = inst.encode_reference(str(ref_audio), denoise=denoise)
                        if latent_out:
                            latent_out.parent.mkdir(parents=True, exist_ok=True)
                            import numpy as np

                            np.savez_compressed(
                                str(latent_out),
                                speaker_emb=np.asarray(spk_emb),
                                ref_codes=np.asarray(ref_codes),
                            )
                        holder.state = "READY"
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "latent_path": str(latent_out) if latent_out else None,
                                "speaker_emb_shape": list(getattr(spk_emb, "shape", [])),
                            },
                        )
                    except Exception as exc:
                        holder.state = "ERROR"
                        holder.last_error = str(exc)
                        self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/synthesize":
                engine_id = str(body.get("engine_id") or "vieneu")
                precision = str(body.get("precision") or "int8")
                threads = int(body.get("threads") or 4)
                cache_dir = str(body.get("models_cache_dir") or "")
                text = str(body.get("text") or "").strip()
                out_path = Path(str(body.get("output_path") or ""))
                voice_id = body.get("voice_id")
                ref_audio = body.get("reference_audio_path")
                latent_path = body.get("latent_path")
                task_id = str(body.get("task_id") or "")
                temp_raw = body.get("temperature")
                top_k_raw = body.get("top_k")
                top_p_raw = body.get("top_p")
                temperature = max(0.45, min(1.05, float(temp_raw))) if temp_raw is not None else 0.8
                top_k = max(10, min(60, int(top_k_raw))) if top_k_raw is not None else 25
                top_p = max(0.75, min(0.99, float(top_p_raw))) if top_p_raw is not None else 0.95

                if not text:
                    self._send_json(400, {"ok": False, "error": "Nội dung văn bản rỗng."})
                    return

                holder.cancel_event.clear()
                with holder.lock:
                    holder.active_task_id = task_id or None
                    try:
                        inst = holder.ensure_loaded(engine_id, precision, threads, cache_dir)
                        if holder.cancel_event.is_set():
                            holder.state = "READY"
                            holder.active_task_id = None
                            self._send_json(409, {"ok": False, "cancelled": True, "error": "Đã hủy tổng hợp."})
                            return

                        holder.state = "BUSY"
                        t0 = time.perf_counter()
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        tmp_out = out_path.with_suffix(".tmp.wav")

                        if engine_id == "vieneu":
                            voice_arg: Any = None
                            ref_arg: Any = None
                            if latent_path and Path(str(latent_path)).is_file():
                                import numpy as np

                                data = np.load(str(latent_path))
                                voice_arg = {
                                    "speaker_emb": data["speaker_emb"].tolist(),
                                    "codes": data["ref_codes"].tolist(),
                                }
                            elif ref_audio and Path(str(ref_audio)).is_file():
                                ref_arg = str(ref_audio)
                            else:
                                voice_arg = str(voice_id or "Hải Đăng")

                            with _adaptive_worker_thread_priority() as user_active:
                                wav = inst.infer(
                                    text,
                                    voice=voice_arg,
                                    ref_audio=ref_arg,
                                    temperature=temperature,
                                    top_k=top_k,
                                    top_p=top_p,
                                    apply_watermark=False,
                                )
                            if user_active:
                                time.sleep(0.015)
                            inst.save(wav, str(tmp_out))

                        os.replace(str(tmp_out), str(out_path))
                        synth_s = round(time.perf_counter() - t0, 3)
                        wav_meta = _probe_wav(out_path)
                        holder.state = "READY"
                        holder.active_task_id = None
                        self._send_json(
                            200,
                            {
                                "ok": True,
                                "audio_path": str(out_path),
                                **wav_meta,
                                "synth_seconds": synth_s,
                                "engine_id": holder.loaded_engine,
                                "precision": holder.loaded_precision,
                            },
                        )
                    except Exception as exc:
                        holder.state = "ERROR"
                        holder.active_task_id = None
                        holder.last_error = str(exc)
                        self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if self.path == "/separate_stems":
                input_wav = Path(str(body.get("input_wav_path") or ""))
                inst_out = Path(str(body.get("instrumental_out_path") or ""))
                voc_out = Path(str(body.get("vocals_out_path") or ""))
                threads = int(body.get("threads") or 4)
                cache_dir = str(body.get("models_cache_dir") or "")
                task_id = str(body.get("task_id") or "")
                if not input_wav.is_file():
                    self._send_json(400, {"ok": False, "error": "Không tìm thấy file WAV nguồn để tách giọng gốc."})
                    return

                holder.cancel_event.clear()
                with holder.lock:
                    holder.active_task_id = task_id or None
                    try:
                        # Unload TTS model before loading UVR ONNX so peak RAM stays bounded on 16GB CPU laptops
                        holder.unload_locked()
                        holder.state = "BUSY"
                        t0 = time.perf_counter()
                        res = _uvr_separate_audio(
                            input_wav,
                            inst_out,
                            voc_out,
                            models_cache_dir=cache_dir,
                            threads=threads,
                            cancel_event=holder.cancel_event,
                        )
                        res["uvr_seconds"] = round(time.perf_counter() - t0, 3)
                        holder.state = "READY"
                        holder.active_task_id = None
                        self._send_json(200, res)
                    except Exception as exc:
                        holder.state = "ERROR"
                        holder.active_task_id = None
                        holder.last_error = str(exc)
                        self._send_json(500, {"ok": False, "error": str(exc)})
                return

            self._send_json(404, {"ok": False, "error": "Not found"})

    return _Handler


def main() -> None:
    token_line = sys.stdin.readline().strip()
    if not token_line:
        print(json.dumps({"error": "Missing worker auth token on stdin"}), flush=True)
        sys.exit(2)

    holder = _EngineHolder()
    server_ref: Dict[str, Any] = {}
    handler_cls = _build_handler(holder, token_line, server_ref)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    server_ref["srv"] = srv
    port = srv.server_address[1]
    print(json.dumps({"ready": True, "port": port, "pid": os.getpid()}), flush=True)
    try:
        srv.serve_forever(poll_interval=0.25)
    finally:
        with holder.lock:
            holder.unload_locked()
        srv.server_close()


if __name__ == "__main__":
    main()
