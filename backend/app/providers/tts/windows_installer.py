"""Safe Windows 11 x64 environment checker, dependency installer, and HF model cache manager."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.config import get_settings

_CACHE_LOCK = threading.Lock()
_PKG_CACHE: Tuple[float, Dict[str, bool]] | None = None
_MODEL_CACHED_CACHE: Dict[Tuple[str, str, str], Tuple[float, bool]] = {}
_CACHE_SIZE_CACHE: Dict[Tuple[str, str], Tuple[float, float]] = {}
_PKG_CACHE_TTL_S = 60.0
_MODEL_CACHE_TTL_S = 30.0


def invalidate_tts_env_cache() -> None:
    """Clear cached package probe & HuggingFace model cache metadata."""
    global _PKG_CACHE
    with _CACHE_LOCK:
        _PKG_CACHE = None
        _MODEL_CACHED_CACHE.clear()
        _CACHE_SIZE_CACHE.clear()

_TORCH_FREE_BASE_DEPS = [
    "numpy>=1.26.0",
    "onnxruntime>=1.20.0",
    "tokenizers>=0.20.0",
    "huggingface_hub>=0.23.0",
    "soundfile>=0.12.1",
    "scipy>=1.10.0",
    "PyYAML>=6.0",
    "soxr>=1.0.0",
    "kaldi-native-fbank>=1.20",
    "sea-g2p>=0.9.1",
    "sounddevice>=0.5.2",
]

_ENGINE_PACKAGES = {
    "vieneu": "vieneu==3.8.7",
}


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def get_system_ram_info() -> Dict[str, Any]:
    if os.name == "nt":
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return {
                "total_ram_mb": round(stat.ullTotalPhys / (1024 * 1024), 1),
                "available_ram_mb": round(stat.ullAvailPhys / (1024 * 1024), 1),
                "ram_used_percent": float(stat.dwMemoryLoad),
            }
    return {"total_ram_mb": 0.0, "available_ram_mb": 0.0, "ram_used_percent": 0.0}


def get_cpu_capabilities() -> Dict[str, Any]:
    avx2_supported: Optional[bool] = None
    if os.name == "nt":
        try:
            # PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
            avx2_supported = bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
        except Exception:
            avx2_supported = None
    return {
        "logical_cores": os.cpu_count() or 1,
        "avx2_supported": avx2_supported,
        "cuda_required": False,
        "pytorch_required": False,
    }


def get_disk_space_info(path: Path) -> Dict[str, float]:
    target = path if path.exists() else path.parent
    usage = shutil.disk_usage(str(target))
    return {
        "total_gb": round(usage.total / (1024 ** 3), 2),
        "free_gb": round(usage.free / (1024 ** 3), 2),
    }


def get_tts_venv_python() -> Optional[Path]:
    settings = get_settings()
    cand = settings.tts_venv_dir / "Scripts" / "python.exe"
    if cand.is_file():
        return cand
    posix_cand = settings.tts_venv_dir / "bin" / "python"
    if posix_cand.is_file():
        return posix_cand
    return None


def probe_tts_packages(*, force_refresh: bool = False) -> Dict[str, bool]:
    global _PKG_CACHE
    now = time.monotonic()
    if not force_refresh:
        with _CACHE_LOCK:
            if _PKG_CACHE is not None and (now - _PKG_CACHE[0]) < _PKG_CACHE_TTL_S:
                return dict(_PKG_CACHE[1])

    venv_py = get_tts_venv_python()
    if venv_py is None:
        result = {
            "venv_ready": False,
            "onnxruntime": False,
            "vieneu": False,
            "sea_g2p": False,
            "soundfile": False,
        }
        with _CACHE_LOCK:
            _PKG_CACHE = (now, dict(result))
        return result
    cmd = [
        str(venv_py),
        "-c",
        (
            "import importlib.util, json; "
            "mods=['onnxruntime','vieneu','sea_g2p','soundfile','huggingface_hub']; "
            "print(json.dumps({m: importlib.util.find_spec(m) is not None for m in mods}))"
        ),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, shell=False)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            result = {"venv_ready": True, **data}
            with _CACHE_LOCK:
                _PKG_CACHE = (now, dict(result))
            return result
    except Exception:
        pass
    return {
        "venv_ready": True,
        "onnxruntime": False,
        "vieneu": False,
        "sea_g2p": False,
        "soundfile": False,
    }


def _repo_cache_size_mb(cache_root: Path, repo_ids: List[str]) -> float:
    hub_dir = cache_root / "hub"
    total_bytes = 0
    for rid in repo_ids:
        target = hub_dir / ("models--" + rid.replace("/", "--"))
        if target.is_dir():
            for f in target.rglob("*"):
                if f.is_file():
                    try:
                        total_bytes += f.stat().st_size
                    except OSError:
                        pass
    return round(total_bytes / (1024 * 1024), 1)


def is_engine_model_cached(engine_id: str, cache_root: Path, precision: str = "int8", *, force_refresh: bool = False) -> bool:
    key = (engine_id, str(cache_root.resolve()), precision)
    now = time.monotonic()
    if not force_refresh:
        with _CACHE_LOCK:
            hit = _MODEL_CACHED_CACHE.get(key)
            if hit is not None and (now - hit[0]) < _MODEL_CACHE_TTL_S:
                return hit[1]
    cached = False
    hub_dir = cache_root / "hub"
    if engine_id == "vieneu":
        sub = "onnx_int8" if precision == "int8" else "onnx_update"
        repo_dir = hub_dir / "models--pnnbao-ump--VieNeu-TTS-v3-Turbo" / "snapshots"
        if repo_dir.is_dir():
            has_backbone = any((snap / sub / "vieneu_backbone_shared.data").is_file() for snap in repo_dir.iterdir() if snap.is_dir())
            has_codec = (
                (hub_dir / "models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano-ONNX" / "snapshots").is_dir()
                or (hub_dir / "models--OpenMOSS-Team--MOSS-Audio-Tokenizer-Nano" / "snapshots").is_dir()
            )
            cached = has_backbone and has_codec
    with _CACHE_LOCK:
        _MODEL_CACHED_CACHE[key] = (now, cached)
    return cached


def get_engine_cache_size_mb(engine_id: str, cache_root: Path, *, force_refresh: bool = False) -> float:
    key = (engine_id, str(cache_root.resolve()))
    now = time.monotonic()
    if not force_refresh:
        with _CACHE_LOCK:
            hit = _CACHE_SIZE_CACHE.get(key)
            if hit is not None and (now - hit[0]) < _MODEL_CACHE_TTL_S:
                return hit[1]
    size_mb = 0.0
    if engine_id == "vieneu":
        size_mb = _repo_cache_size_mb(
            cache_root,
            [
                "pnnbao-ump/VieNeu-TTS-v3-Turbo",
                "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX",
                "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano",
            ],
        )
    with _CACHE_LOCK:
        _CACHE_SIZE_CACHE[key] = (now, size_mb)
    return size_mb


def inspect_windows_environment(cache_root: Optional[Path] = None, *, force_refresh: bool = False) -> Dict[str, Any]:
    if force_refresh:
        invalidate_tts_env_cache()
    settings = get_settings()
    resolved_cache = (cache_root or settings.tts_models_cache_dir).resolve()
    ram = get_system_ram_info()
    cpu = get_cpu_capabilities()
    disk = get_disk_space_info(resolved_cache)
    pkgs = probe_tts_packages(force_refresh=force_refresh)
    shared_cache_mb = get_engine_cache_size_mb("vieneu", resolved_cache, force_refresh=force_refresh)
    return {
        "os": os.name,
        "python_version": sys.version.split()[0],
        "tts_venv_path": str(settings.tts_venv_dir),
        "models_cache_dir": str(resolved_cache),
        "ram": ram,
        "cpu": cpu,
        "disk": disk,
        "packages": pkgs,
        "models": {
            "vieneu_int8": {
                "cached": is_engine_model_cached("vieneu", resolved_cache, "int8", force_refresh=force_refresh),
                "cache_mb": shared_cache_mb,
            },
            "vieneu_fp32": {
                "cached": is_engine_model_cached("vieneu", resolved_cache, "fp32", force_refresh=force_refresh),
                "cache_mb": shared_cache_mb,
            },
        },
    }


def install_local_tts_engine(
    engine_id: str,
    *,
    precision: str = "int8",
    download_model: bool = True,
    models_cache_dir: Optional[Path] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Install controlled Torch-free ONNX deps into backend/.venv_tts and optionally cache weights."""
    if engine_id not in _ENGINE_PACKAGES:
        raise ValueError(f"Engine không hợp lệ: {engine_id}")

    settings = get_settings()
    settings.ensure_storage_dirs()
    cache_root = (models_cache_dir or settings.tts_models_cache_dir).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    disk = get_disk_space_info(cache_root)
    if disk["free_gb"] < 2.5:
        raise RuntimeError(f"Dung lượng ổ đĩa trống quá thấp ({disk['free_gb']} GB < 2.5 GB tối thiểu).")

    def _report(pct: float, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    venv_py = get_tts_venv_python()
    if venv_py is None:
        _report(5.0, f"Đang tạo môi trường tách biệt tại {settings.tts_venv_dir}...")
        subprocess.run(
            [sys.executable, "-m", "venv", str(settings.tts_venv_dir)],
            check=True,
            capture_output=True,
            text=True,
            shell=False,
        )
        venv_py = get_tts_venv_python()
        if venv_py is None:
            raise RuntimeError("Không thể khởi tạo Python virtual environment cho Local TTS.")

    pkgs = probe_tts_packages()
    need_base = not (pkgs.get("onnxruntime") and pkgs.get("soundfile") and pkgs.get("sea_g2p") and pkgs.get("huggingface_hub"))
    if need_base:
        _report(20.0, "Đang cài đặt thư viện ONNX CPU nền (không PyTorch, không CUDA)...")
        proc = subprocess.run(
            [str(venv_py), "-m", "pip", "install", "--no-input", *_TORCH_FREE_BASE_DEPS],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Cài thư viện ONNX nền thất bại: {proc.stderr[-600:]}")

    if not pkgs.get(engine_id):
        _report(45.0, f"Đang cài gói engine {engine_id} (chế độ --no-deps sạch)...")
        proc = subprocess.run(
            [str(venv_py), "-m", "pip", "install", "--no-input", "--no-deps", _ENGINE_PACKAGES[engine_id]],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=300,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Cài engine '{engine_id}' thất bại: {proc.stderr[-600:]}")

    if download_model:
        _report(60.0, f"Đang tải và kiểm tra trọng số model {engine_id} ({precision}) vào {cache_root}...")
        dl_script = _build_model_download_script(engine_id, precision)
        env = os.environ.copy()
        env["HF_HOME"] = str(cache_root)
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        proc = subprocess.run(
            [str(venv_py), "-c", dl_script],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
            timeout=1800,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Tải model '{engine_id}' thất bại: {proc.stderr[-600:] or proc.stdout[-400:]}")

    _report(100.0, f"Đã sẵn sàng engine {engine_id}.")
    invalidate_tts_env_cache()
    return inspect_windows_environment(cache_root, force_refresh=True)


def _build_model_download_script(engine_id: str, precision: str) -> str:
    if engine_id == "vieneu":
        sub = "onnx_int8" if precision == "int8" else "onnx_update"
        return (
            "from huggingface_hub import hf_hub_download; "
            f"sub='{sub}'; "
            "repo='pnnbao-ump/VieNeu-TTS-v3-Turbo'; "
            "files=['config.json','NOTICE','LICENSE','denoiser.onnx','speaker_encoder.onnx',"
            "f'{sub}/config.json',f'{sub}/tokenizer.json',f'{sub}/vieneu_prefill.onnx',"
            "f'{sub}/vieneu_decode_step.onnx',f'{sub}/vieneu_acoustic_cached.onnx',"
            "f'{sub}/vieneu_backbone_shared.data',f'{sub}/vieneu_v3_heads.npz']; "
            "[hf_hub_download(repo_id=repo, filename=fn) for fn in files]; "
            "codec_repo='OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano'; "
            "from huggingface_hub import snapshot_download; "
            "snapshot_download(repo_id=codec_repo); "
            "print('OK vieneu')"
        )
    raise ValueError(f"Unsupported Local TTS engine: {engine_id}")
