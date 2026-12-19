"""VieNeu-TTS v3 Turbo (ONNX CPU) provider adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from app.providers.tts.audio_result import (
    TTSAudioResult,
    TTSEngineInfo,
    TTSEngineStatus,
    TTSErrorInfo,
    TTSVoiceProfile,
)
from app.providers.tts.base import LocalTTSProviderError, TTSProvider
from app.providers.tts.local_tts_manager import local_tts_manager

_EMOTION_PREFIX_MAP = {
    "chuckle": "[cười]",
    "cuoi": "[cười]",
    "cười": "[cười]",
    "sigh": "[thở dài]",
    "tho dai": "[thở dài]",
    "thở dài": "[thở dài]",
    "clear_throat": "[hắng giọng]",
    "hang giong": "[hắng giọng]",
    "hắng giọng": "[hắng giọng]",
}


class VieNeuTTSProvider(TTSProvider):
    """Adapter around VieNeu-TTS v3 Turbo running Torch-free on ONNX Runtime CPU."""

    engine_id = "vieneu"

    def get_model_info(self) -> TTSEngineInfo:
        return TTSEngineInfo(
            engine_id="vieneu",
            display_name="VieNeu-TTS v3 Turbo (ONNX CPU)",
            model_id="pnnbao-ump/VieNeu-TTS-v3-Turbo",
            default_voice_id="Hải Đăng",
            sample_rate=48000,
            license_spdx="Apache-2.0",
            weights_license="Apache-2.0 (Model) + Apache-2.0 (MOSS-Audio-Tokenizer-Nano)",
            supports_local_wav_cloning=True,
            supports_zip_voice_import=False,
            supports_emotion_cues=True,
            supported_precisions=["int8", "fp32"],
            supported_languages=["vi", "en"],
            description="Engine TTS tiếng Việt & song ngữ Anh-Việt chạy 100% ONNX CPU, 48 kHz, 10 giọng tuyển chọn (đủ 3 miền Bắc–Trung–Nam) & clone giọng từ WAV nội bộ.",
            notes="Hỗ trợ [cười], [thở dài], [hắng giọng] thử nghiệm; không tự chuyển sang v3 Nano.",
        )

    def get_engine_status(self) -> TTSEngineStatus:
        st = local_tts_manager.get_status()
        pkgs = st.get("packages") or {}
        cache = st.get("model_cache") or {}
        installed = bool(pkgs.get("venv_ready") and pkgs.get("onnxruntime") and pkgs.get("vieneu"))
        precision = st.get("loaded_precision") or "int8"
        cached = bool(cache.get("vieneu_int8_cached") if precision == "int8" else cache.get("vieneu_fp32_cached"))
        return TTSEngineStatus(
            engine_id=self.engine_id,
            installed=installed,
            model_cached=cached,
            model_loaded=bool(st.get("loaded_engine") == self.engine_id),
            worker_state=st.get("state", "STOPPED"),
            precision=precision,
            cache_size_mb=float(cache.get("vieneu_cache_mb") or 0.0),
            error_message=st.get("last_error") if st.get("loaded_engine") in (None, self.engine_id) else None,
            capabilities=self.get_model_info(),
        )

    def health_check(self) -> Dict[str, Any]:
        st = self.get_engine_status()
        return {
            "ok": st.installed and st.worker_state != "ERROR",
            "engine_id": self.engine_id,
            "installed": st.installed,
            "model_cached": st.model_cached,
            "model_loaded": st.model_loaded,
            "worker_state": st.worker_state,
            "error_message": st.error_message,
        }

    def list_voices(self, precision: str = "int8") -> List[TTSVoiceProfile]:
        try:
            raw_voices = local_tts_manager.list_engine_voices(self.engine_id, precision=precision)
        except Exception as exc:
            raise LocalTTSProviderError(f"Không thể tải danh sách giọng VieNeu-TTS: {exc}", retryable=True) from exc

        profiles: List[TTSVoiceProfile] = []
        for item in raw_voices:
            profiles.append(
                TTSVoiceProfile(
                    voice_id=str(item.get("voice_id") or ""),
                    provider_id=self.engine_id,
                    display_name=str(item.get("display_name") or item.get("voice_id") or ""),
                    gender=item.get("gender"),
                    language=str(item.get("language") or "vi"),
                    accent=item.get("accent"),
                    voice_type="PRESET",
                    model_version=f"v3-turbo-{precision}",
                    description=str(item.get("description") or ""),
                    featured_rank=item.get("featured_rank"),
                    style_tag=item.get("style_tag"),
                    metadata={"label": item.get("label") or item.get("display_name") or ""},
                )
            )
        return profiles

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        voice_id: Optional[str] = None,
        reference_audio_path: Optional[Path] = None,
        language: str = "vi",
        speed: float = 1.0,
        style: Optional[str] = None,
        precision: Optional[str] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> TTSAudioResult:
        prec = (precision or "int8").lower()
        if prec not in {"int8", "fp32"}:
            prec = "int8"

        synth_text = text.strip()
        if not synth_text:
            return TTSAudioResult(
                ok=False,
                provider_id=self.engine_id,
                model_id=f"v3-turbo-{prec}",
                voice_id=voice_id or "Hải Đăng",
                error=TTSErrorInfo(code="empty_text", message="Văn bản tổng hợp trống.", retryable=False),
            )

        style_key = (style or "").strip().lower()
        if style_key and style_key not in {"neutral", "default"}:
            cue = _EMOTION_PREFIX_MAP.get(style_key)
            if cue and cue not in synth_text:
                synth_text = f"{cue} {synth_text}"

        latent_path: Optional[Path] = None
        if extra_params and extra_params.get("latent_path"):
            cand = Path(str(extra_params["latent_path"]))
            if cand.is_file():
                latent_path = cand

        prosody = dict((extra_params or {}).get("prosody") or {})
        temp_val = prosody.get("temperature")
        top_k_val = prosody.get("top_k")
        top_p_val = prosody.get("top_p")

        task_id = str((extra_params or {}).get("task_id") or f"vieneu_{output_path.stem}")
        allow_during_export = bool((extra_params or {}).get("allow_during_export", False))

        try:
            res = local_tts_manager.synthesize_task(
                task_id=task_id,
                engine_id=self.engine_id,
                text=synth_text,
                output_path=output_path,
                voice_id=voice_id or "Hải Đăng",
                reference_audio_path=reference_audio_path,
                latent_path=latent_path,
                precision=prec,
                temperature=float(temp_val) if temp_val is not None else None,
                top_k=int(top_k_val) if top_k_val is not None else None,
                top_p=float(top_p_val) if top_p_val is not None else None,
                allow_during_export=allow_during_export,
            )
        except Exception as exc:
            return TTSAudioResult(
                ok=False,
                provider_id=self.engine_id,
                model_id=f"v3-turbo-{prec}",
                voice_id=voice_id or "Hải Đăng",
                error=TTSErrorInfo(code="synthesis_failed", message=str(exc), retryable=True),
            )

        return TTSAudioResult(
            ok=True,
            audio_path=str(res.get("audio_path") or output_path),
            sample_rate=int(res.get("sample_rate") or 48000),
            channels=int(res.get("channels") or 1),
            duration_seconds=float(res.get("duration_seconds") or 0.0),
            provider_id=self.engine_id,
            model_id=f"v3-turbo-{prec}",
            voice_id=voice_id or "Hải Đăng",
            generation_metadata={
                "synth_seconds": res.get("synth_seconds"),
                "precision": prec,
                "language": language,
                "requested_speed": speed,
                "style": style or "neutral",
                "prosody": prosody,
            },
        )

    def clone_voice(
        self,
        reference_audio_path: Path,
        display_name: str,
        *,
        voice_id: Optional[str] = None,
        project_id: Optional[str] = None,
        latent_output_path: Optional[Path] = None,
        denoise: bool = True,
    ) -> TTSVoiceProfile:
        if latent_output_path is None:
            raise LocalTTSProviderError("Thiếu đường dẫn lưu đặc trưng giọng clone (.npz).", retryable=False)
        res = local_tts_manager.clone_voice(
            engine_id=self.engine_id,
            reference_audio_path=reference_audio_path,
            latent_output_path=latent_output_path,
            denoise=denoise,
        )
        vid = voice_id or f"clone_{reference_audio_path.stem}"
        return TTSVoiceProfile(
            voice_id=vid,
            provider_id=self.engine_id,
            display_name=display_name,
            language="vi",
            voice_type="CLONED",
            reference_audio_path=str(reference_audio_path),
            model_version="v3-turbo-onnx",
            description="Giọng clone cục bộ bằng VieNeu-TTS v3 Turbo (ONNX CPU).",
            project_id=project_id,
            metadata={
                "latent_path": str(res.get("latent_path") or latent_output_path),
                "speaker_emb_shape": res.get("speaker_emb_shape"),
            },
        )

    def cancel(self, task_id: Optional[str] = None) -> bool:
        return local_tts_manager.cancel_current()
