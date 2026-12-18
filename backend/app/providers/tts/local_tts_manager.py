"""Resource-aware Local TTS Worker lifecycle manager for CPU-only Windows hosts."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import logging
import os
import secrets
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import httpx

from app.config import get_settings
from app.providers.tts.audio_result import ResourceProfile, WorkerState
from app.providers.tts.windows_installer import (
    get_engine_cache_size_mb,
    get_system_ram_info,
    get_tts_venv_python,
    is_engine_model_cached,
    probe_tts_packages,
)

logger = logging.getLogger("vietdub.tts")

PROFILE_PRESETS: Dict[str, Dict[str, Any]] = {
    "eco": {"cpu_threads": 2, "concurrency": 1, "ram_pause_threshold_mb": 2560, "label": "Eco (Tiết kiệm CPU/Nhiệt)"},
    "balanced": {"cpu_threads": 4, "concurrency": 1, "ram_pause_threshold_mb": 2048, "label": "Balanced (Khuyến nghị mặc định)"},
    "performance": {"cpu_threads": 8, "concurrency": 1, "ram_pause_threshold_mb": 1536, "label": "Performance (Ưu tiên tốc độ)"},
}


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


def _ft_to_int(ft: _FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


class _SystemCpuMonitor:
    def __init__(self) -> None:
        self._last_idle = 0
        self._last_kernel = 0
        self._last_user = 0
        self._sample()

    def _sample(self) -> Optional[float]:
        if os.name != "nt":
            return None
        idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            return None
        i, k, u = _ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user)
        di = i - self._last_idle
        dk = k - self._last_kernel
        du = u - self._last_user
        self._last_idle, self._last_kernel, self._last_user = i, k, u
        total = dk + du
        if total <= 0:
            return None
        busy = max(0, total - di)
        return round(min(100.0, (busy / total) * 100.0), 1)

    def read_pct(self) -> Optional[float]:
        return self._sample()


class LocalTTSManager:
    """Owns the isolated Local TTS Worker OS process, bounded queue, and CPU/RAM guards."""

    MAX_QUEUE_DEPTH = 32

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._synth_sem = threading.Semaphore(1)
        self._queue_ids: deque[str] = deque()
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._port: Optional[int] = None
        self._token: Optional[str] = None
        self._client: Optional[httpx.Client] = None
        self._state: WorkerState = "STOPPED"
        self._last_error: Optional[str] = None
        self._loaded_engine: Optional[str] = None
        self._loaded_precision: Optional[str] = None
        self._loading_progress: float = 0.0
        self._loading_message: str = ""
        self._rss_mb: float = 0.0
        self._peak_rss_mb: float = 0.0
        self._worker_cpu_pct: float = 0.0
        self._memory_warning: Optional[str] = None
        self._auto_paused_for_ram: bool = False
        self._resource_profile: ResourceProfile = "balanced"
        self._cpu_threads: int = 4
        self._ram_pause_threshold_mb: int = 2048
        self._pause_during_heavy_export: bool = True
        self._models_cache_dir: Optional[Path] = None
        self._heavy_export_active_fn: Optional[Callable[[], bool]] = None
        self._cpu_monitor = _SystemCpuMonitor()

    def register_heavy_export_checker(self, checker: Callable[[], bool]) -> None:
        self._heavy_export_active_fn = checker

    def apply_settings(
        self,
        *,
        resource_profile: Optional[str] = None,
        cpu_threads: Optional[int] = None,
        ram_pause_threshold_mb: Optional[int] = None,
        pause_during_heavy_export: Optional[bool] = None,
        models_cache_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if resource_profile in PROFILE_PRESETS:
                self._resource_profile = resource_profile  # type: ignore[assignment]
                preset = PROFILE_PRESETS[resource_profile]
                if cpu_threads is None:
                    self._cpu_threads = int(preset["cpu_threads"])
                if ram_pause_threshold_mb is None:
                    self._ram_pause_threshold_mb = int(preset["ram_pause_threshold_mb"])
            if cpu_threads is not None:
                self._cpu_threads = max(1, min(16, int(cpu_threads)))
            if ram_pause_threshold_mb is not None:
                self._ram_pause_threshold_mb = max(512, min(8192, int(ram_pause_threshold_mb)))
            if pause_during_heavy_export is not None:
                self._pause_during_heavy_export = bool(pause_during_heavy_export)
            if models_cache_dir is not None and str(models_cache_dir).strip():
                self._models_cache_dir = Path(str(models_cache_dir).strip()).expanduser().resolve()
        return self.get_status()

    def _effective_cache_dir(self) -> Path:
        settings = get_settings()
        return (self._models_cache_dir or settings.tts_models_cache_dir).resolve()

    def _is_alive_locked(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._port is not None

    def start_worker(self) -> Dict[str, Any]:
        with self._lock:
            if self._is_alive_locked():
                return self.get_status()

            venv_py = get_tts_venv_python()
            if venv_py is None:
                self._state = "ERROR"
                self._last_error = "Môi trường Local TTS (backend/.venv_tts) chưa được cài đặt."
                raise RuntimeError(self._last_error)

            self._state = "STARTING"
            self._last_error = None
            settings = get_settings()
            backend_root = Path(__file__).resolve().parents[3]
            worker_script = Path(__file__).resolve().with_name("worker_process.py")
            cache_dir = self._effective_cache_dir()
            cache_dir.mkdir(parents=True, exist_ok=True)

            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env["PYTHONUNBUFFERED"] = "1"
            env["HF_HOME"] = str(cache_dir)
            env["OMP_NUM_THREADS"] = str(self._cpu_threads)

            token = secrets.token_urlsafe(32)
            creationflags = 0
            if os.name == "nt":
                # BELOW_NORMAL_PRIORITY_CLASS + CREATE_NO_WINDOW keeps UI responsive on laptop CPU
                creationflags = 0x00004000 | 0x08000000

            proc = subprocess.Popen(
                [str(venv_py), str(worker_script)],
                cwd=str(backend_root),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                creationflags=creationflags,
                shell=False,
            )
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(token + "\n")
                proc.stdin.flush()

                deadline = time.monotonic() + 20.0
                ready_info = None
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        stderr_out = proc.stderr.read() if proc.stderr else ""
                        raise RuntimeError(f"TTS worker thoát sớm (rc={proc.returncode}): {stderr_out[-400:]}")
                    line = proc.stdout.readline()
                    if line:
                        try:
                            data = json.loads(line.strip())
                            if data.get("ready") and data.get("port"):
                                ready_info = data
                                break
                            if data.get("error"):
                                raise RuntimeError(str(data["error"]))
                        except json.JSONDecodeError:
                            continue

                if not ready_info:
                    raise RuntimeError("Hết thời gian chờ Local TTS Worker khởi động.")

                self._proc = proc
                self._port = int(ready_info["port"])
                self._token = token
                self._client = httpx.Client(
                    base_url=f"http://127.0.0.1:{self._port}",
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=httpx.Timeout(connect=5.0, read=600.0, write=30.0, pool=10.0),
                )
                self._state = "READY"
                self._memory_warning = None
                self._resume_event.set()
            except Exception as exc:
                self._cleanup_process_locked(proc)
                self._state = "ERROR"
                self._last_error = str(exc)
                raise
        return self.get_status()

    def _cleanup_process_locked(self, proc: Optional[subprocess.Popen[str]] = None) -> None:
        target = proc or self._proc
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        if target is not None:
            try:
                if target.poll() is None:
                    target.terminate()
                    target.wait(timeout=3.0)
            except Exception:
                try:
                    target.kill()
                except Exception:
                    pass
        if proc is None:
            self._proc = None
            self._port = None
            self._token = None
            self._loaded_engine = None
            self._loaded_precision = None
            self._loading_progress = 0.0
            self._loading_message = ""
            self._rss_mb = 0.0

    def stop_worker(self) -> Dict[str, Any]:
        with self._lock:
            self._resume_event.set()
            if self._client is not None and self._is_alive_locked():
                try:
                    self._client.post("/shutdown", json={}, timeout=3.0)
                except Exception:
                    pass
            self._cleanup_process_locked()
            self._state = "STOPPED"
            self._last_error = None
        return self.get_status()

    def pause(self, reason: Optional[str] = None, *, auto_ram: bool = False) -> Dict[str, Any]:
        with self._lock:
            self._resume_event.clear()
            self._auto_paused_for_ram = bool(auto_ram)
            if self._state not in ("STOPPED", "ERROR"):
                self._state = "PAUSED"
            if reason:
                self._memory_warning = reason
        return self.get_status()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            self._memory_warning = None
            self._auto_paused_for_ram = False
            if self._state == "PAUSED":
                self._state = "READY" if self._is_alive_locked() else "STOPPED"
            self._resume_event.set()
        return self.get_status()

    def cancel_current(self) -> bool:
        with self._lock:
            if not self._is_alive_locked() or self._client is None:
                return False
            try:
                resp = self._client.post("/cancel", json={}, timeout=5.0)
                return resp.status_code == 200
            except Exception:
                return False

    def load_model(self, engine_id: str, precision: Optional[str] = None) -> Dict[str, Any]:
        self.start_worker()
        with self._lock:
            if not self._client:
                raise RuntimeError("Worker chưa sẵn sàng.")
            self._state = "LOADING_MODEL"
            self._loading_progress = 15.0
            self._loading_message = f"Đang tải model {engine_id}..."
            payload = {
                "engine_id": engine_id,
                "precision": precision or ("int8" if engine_id == "vieneu" else "fp32"),
                "threads": self._cpu_threads,
                "models_cache_dir": str(self._effective_cache_dir()),
            }
        try:
            resp = self._client.post("/load", json=payload, timeout=1800.0)
            data = resp.json()
            if resp.status_code != 200 or not data.get("ok"):
                raise RuntimeError(data.get("error") or f"HTTP {resp.status_code}")
            with self._lock:
                self._sync_worker_telemetry_locked(data)
                self._state = "READY"
            return self.get_status()
        except Exception as exc:
            with self._lock:
                self._state = "ERROR"
                self._last_error = str(exc)
            raise

    def unload_model(self) -> Dict[str, Any]:
        with self._lock:
            if not self._is_alive_locked() or self._client is None:
                self._loaded_engine = None
                self._loaded_precision = None
                self._loading_progress = 0.0
                return self.get_status()
            client = self._client
        try:
            resp = client.post("/unload", json={}, timeout=15.0)
            data = resp.json()
            with self._lock:
                self._sync_worker_telemetry_locked(data)
                self._loaded_engine = None
                self._loaded_precision = None
                self._state = "READY"
        except Exception:
            self.stop_worker()
        return self.get_status()

    def _sync_worker_telemetry_locked(self, data: Dict[str, Any]) -> None:
        self._loaded_engine = data.get("loaded_engine")
        self._loaded_precision = data.get("loaded_precision")
        self._loading_progress = float(data.get("loading_progress") or 0.0)
        self._loading_message = str(data.get("loading_message") or "")
        self._rss_mb = float(data.get("rss_mb") or self._rss_mb)
        self._peak_rss_mb = max(self._peak_rss_mb, float(data.get("peak_rss_mb") or 0.0))
        self._worker_cpu_pct = float(data.get("cpu_percent") or 0.0)
        if data.get("last_error"):
            self._last_error = str(data["last_error"])

    def _check_hardware_guards(self, *, allow_during_export: bool = False) -> None:
        ram = get_system_ram_info()
        avail = ram.get("available_ram_mb", 0.0)
        with self._lock:
            if (
                self._state == "PAUSED"
                and self._auto_paused_for_ram
                and avail >= self._ram_pause_threshold_mb + 256
            ):
                self._memory_warning = None
                self._auto_paused_for_ram = False
                self._state = "READY" if self._is_alive_locked() else "STOPPED"
                self._resume_event.set()

        if not self._resume_event.is_set():
            raise RuntimeError(self._memory_warning or "Local TTS Worker đang tạm dừng.")

        if avail > 0 and avail < self._ram_pause_threshold_mb:
            msg = (
                f"Bộ nhớ RAM khả dụng thấp ({avail:.0f} MB < ngưỡng an toàn {self._ram_pause_threshold_mb} MB) — "
                "tạm dừng tác vụ Local TTS mới để giữ ổn định hệ thống."
            )
            self.pause(msg, auto_ram=True)
            raise RuntimeError(msg)

        if not allow_during_export and self._pause_during_heavy_export and self._heavy_export_active_fn:
            if self._heavy_export_active_fn():
                raise RuntimeError(
                    "Đang có tác vụ xuất video FFmpeg nặng chạy nền — vui lòng đợi xuất xong hoặc tắt tùy chọn "
                    "'Tránh chạy TTS song song khi xuất video' trong Cài đặt."
                )

    def _request_with_recovery(self, path: str, payload: Dict[str, Any], timeout_s: float = 300.0) -> Dict[str, Any]:
        for attempt in range(2):
            self.start_worker()
            with self._lock:
                client = self._client
            if client is None:
                raise RuntimeError("Không thể kết nối Local TTS Worker.")
            try:
                resp = client.post(path, json=payload, timeout=timeout_s)
                data = resp.json()
                if resp.status_code != 200 or not data.get("ok"):
                    raise RuntimeError(data.get("error") or f"Worker lỗi HTTP {resp.status_code}")
                return data
            except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError) as exc:
                logger.warning("TTS worker connection error (attempt %s): %s", attempt + 1, exc)
                with self._lock:
                    self._cleanup_process_locked()
                    self._state = "ERROR"
                    self._last_error = f"Worker mất kết nối: {exc}"
                if attempt == 1:
                    raise RuntimeError(self._last_error) from exc
        raise RuntimeError("Không thể thực hiện yêu cầu Local TTS Worker.")

    def list_engine_voices(self, engine_id: str, precision: Optional[str] = None) -> list[Dict[str, Any]]:
        self._check_hardware_guards(allow_during_export=True)
        with self._synth_sem:
            data = self._request_with_recovery(
                "/list_voices",
                {
                    "engine_id": engine_id,
                    "precision": precision or ("int8" if engine_id == "vieneu" else "fp32"),
                    "threads": self._cpu_threads,
                    "models_cache_dir": str(self._effective_cache_dir()),
                },
                timeout_s=180.0,
            )
            self._refresh_worker_status_quietly()
            return list(data.get("voices") or [])

    def clone_voice(
        self,
        *,
        engine_id: str,
        reference_audio_path: Path,
        latent_output_path: Path,
        precision: Optional[str] = None,
        denoise: bool = True,
    ) -> Dict[str, Any]:
        self._check_hardware_guards(allow_during_export=True)
        with self._synth_sem:
            data = self._request_with_recovery(
                "/clone_voice",
                {
                    "engine_id": engine_id,
                    "precision": precision or "int8",
                    "threads": self._cpu_threads,
                    "models_cache_dir": str(self._effective_cache_dir()),
                    "reference_audio_path": str(reference_audio_path),
                    "latent_output_path": str(latent_output_path),
                    "denoise": denoise,
                },
                timeout_s=300.0,
            )
            self._refresh_worker_status_quietly()
            return data

    def import_voice_pack(self, zip_path: Path, precision: str = "fp32") -> Dict[str, Any]:
        self._check_hardware_guards(allow_during_export=True)
        with self._synth_sem:
            return self._request_with_recovery(
                "/import_voice_pack",
                {
                    "zip_path": str(zip_path),
                    "precision": precision,
                    "threads": self._cpu_threads,
                    "models_cache_dir": str(self._effective_cache_dir()),
                },
                timeout_s=120.0,
            )

    def _run_queued_worker_task(
        self,
        task_id: str,
        *,
        allow_during_export: bool,
        runner: Callable[[], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Enqueue a bounded CPU worker task under hardware/RAM guards and single-task semaphore."""
        with self._lock:
            if len(self._queue_ids) >= self.MAX_QUEUE_DEPTH:
                raise RuntimeError(f"Hàng đợi Local TTS đầy ({self.MAX_QUEUE_DEPTH} mục) — vui lòng đợi bớt tác vụ.")
            self._queue_ids.append(task_id)
        try:
            self._check_hardware_guards(allow_during_export=allow_during_export)
            with self._synth_sem:
                with self._lock:
                    self._state = "BUSY"
                try:
                    return runner()
                finally:
                    with self._lock:
                        self._state = "READY" if self._resume_event.is_set() else "PAUSED"
        finally:
            with self._lock:
                try:
                    self._queue_ids.remove(task_id)
                except ValueError:
                    pass

    def synthesize_task(
        self,
        *,
        task_id: str,
        engine_id: str,
        text: str,
        output_path: Path,
        voice_id: Optional[str] = None,
        reference_audio_path: Optional[Path] = None,
        latent_path: Optional[Path] = None,
        precision: Optional[str] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        allow_during_export: bool = False,
    ) -> Dict[str, Any]:
        def _run() -> Dict[str, Any]:
            data = self._request_with_recovery(
                "/synthesize",
                {
                    "task_id": task_id,
                    "engine_id": engine_id,
                    "precision": precision or ("int8" if engine_id == "vieneu" else "fp32"),
                    "threads": self._cpu_threads,
                    "models_cache_dir": str(self._effective_cache_dir()),
                    "text": text,
                    "output_path": str(output_path),
                    "voice_id": voice_id,
                    "reference_audio_path": str(reference_audio_path) if reference_audio_path else None,
                    "latent_path": str(latent_path) if latent_path else None,
                    **(
                        {
                            "temperature": temperature,
                            "top_k": top_k,
                            "top_p": top_p,
                        }
                        if temperature is not None or top_k is not None or top_p is not None
                        else {}
                    ),
                },
                timeout_s=600.0,
            )
            with self._lock:
                self._loaded_engine = data.get("engine_id") or self._loaded_engine
                self._loaded_precision = data.get("precision") or self._loaded_precision
            self._refresh_worker_status_quietly()
            return data

        return self._run_queued_worker_task(task_id, allow_during_export=allow_during_export, runner=_run)

    def separate_audio_stems(
        self,
        *,
        task_id: str,
        input_wav_path: Path,
        instrumental_out_path: Path,
        vocals_out_path: Path,
        allow_during_export: bool = False,
    ) -> Dict[str, Any]:
        def _run() -> Dict[str, Any]:
            with self._lock:
                self._loaded_engine = None
            data = self._request_with_recovery(
                "/separate_stems",
                {
                    "task_id": task_id,
                    "input_wav_path": str(input_wav_path),
                    "instrumental_out_path": str(instrumental_out_path),
                    "vocals_out_path": str(vocals_out_path),
                    "threads": self._cpu_threads,
                    "models_cache_dir": str(self._effective_cache_dir()),
                },
                timeout_s=900.0,
            )
            self._refresh_worker_status_quietly()
            return data

        return self._run_queued_worker_task(task_id, allow_during_export=allow_during_export, runner=_run)

    def _refresh_worker_status_quietly(self) -> None:
        with self._lock:
            client = self._client
            alive = self._is_alive_locked()
        if not alive or client is None:
            return
        try:
            resp = client.get("/status", timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                with self._lock:
                    self._sync_worker_telemetry_locked(data)
        except Exception:
            pass

    def get_status(self) -> Dict[str, Any]:
        self._refresh_worker_status_quietly()
        ram = get_system_ram_info()
        sys_cpu = self._cpu_monitor.read_pct()
        pkgs = probe_tts_packages()
        cache_dir = self._effective_cache_dir()

        with self._lock:
            alive = self._is_alive_locked()
            if self._proc is not None and self._proc.poll() is not None and self._state not in ("STOPPED", "ERROR"):
                self._state = "ERROR"
                self._last_error = f"Worker process đã dừng bất ngờ (exit code {self._proc.returncode})."
                self._cleanup_process_locked()
                alive = False

            if (
                self._state == "PAUSED"
                and self._auto_paused_for_ram
                and ram["available_ram_mb"] >= self._ram_pause_threshold_mb + 256
            ):
                self._memory_warning = None
                self._auto_paused_for_ram = False
                self._state = "READY" if alive else "STOPPED"
                self._resume_event.set()

            low_ram_warning = None
            if ram["available_ram_mb"] > 0 and ram["available_ram_mb"] < self._ram_pause_threshold_mb:
                low_ram_warning = (
                    f"RAM trống thấp ({ram['available_ram_mb']:.0f} MB < {self._ram_pause_threshold_mb} MB). "
                    "Hạn chế khởi chạy tác vụ mới hoặc giải phóng RAM trước khi tạo giọng."
                )

            return {
                "state": self._state,
                "alive": alive,
                "pid": self._proc.pid if (self._proc and alive) else None,
                "loaded_engine": self._loaded_engine if alive else None,
                "loaded_precision": self._loaded_precision if alive else None,
                "loading_progress": self._loading_progress,
                "loading_message": self._loading_message,
                "queue_depth": len(self._queue_ids),
                "max_queue_depth": self.MAX_QUEUE_DEPTH,
                "concurrency": 1,
                "resource_profile": self._resource_profile,
                "cpu_threads": self._cpu_threads,
                "ram_pause_threshold_mb": self._ram_pause_threshold_mb,
                "pause_during_heavy_export": self._pause_during_heavy_export,
                "models_cache_dir": str(cache_dir),
                "worker_rss_mb": self._rss_mb if alive else 0.0,
                "worker_peak_rss_mb": self._peak_rss_mb,
                "worker_cpu_percent": self._worker_cpu_pct if alive else 0.0,
                "system_ram_total_mb": ram["total_ram_mb"],
                "system_ram_available_mb": ram["available_ram_mb"],
                "system_ram_used_percent": ram["ram_used_percent"],
                "system_cpu_percent": sys_cpu,
                "temperature_celsius": None,
                "temperature_available": False,
                "memory_warning": self._memory_warning or low_ram_warning,
                "last_error": self._last_error,
                "packages": pkgs,
                "model_cache": {
                    "vieneu_int8_cached": is_engine_model_cached("vieneu", cache_dir, "int8"),
                    "vieneu_fp32_cached": is_engine_model_cached("vieneu", cache_dir, "fp32"),
                    "vieneu_cache_mb": get_engine_cache_size_mb("vieneu", cache_dir),
                },
            }


local_tts_manager = LocalTTSManager()
