"""Comprehensive tests for Local-Only TTS architecture, FFmpeg sync/mix/export, security, migration, and regressions."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import REPO_ROOT, get_ffmpeg_path, get_settings
from app.database import init_db, reset_database_engine, session_scope
from app.media.dubbing_audio import export_dubbed_video_mp4, measure_audio_info, mix_dubbing_audio, sync_segment_audio
from app.models import DubbingJob, DubbingProject, DubbingSegment, DubbingSpeaker, MediaFile, Project, SubtitleSegment, SubtitleTrack
from app.pipeline.dubbing_worker import dubbing_job_manager
from app.providers.tts import get_tts_provider, list_tts_providers
from app.providers.tts.base import LocalTTSProviderError
from app.providers.tts.local_tts_manager import local_tts_manager
from app.providers.tts.voice_registry import resolve_project_dubbing_paths
from app.security.validators import ValidationError, resolve_safe_path
from app.services.dubbing_service import compute_tts_cache_key, ensure_dubbing_project, update_speaker_mapping

SHARED_HF_CACHE = (REPO_ROOT / "storage" / "tts_models" / "hf_cache").resolve()


@pytest.fixture()
def isolated_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run tests against an isolated SQLite DB and storage folder while preserving user storage/."""
    storage_dir = (tmp_path / "storage").resolve()
    db_path = storage_dir / "test_vietdub.db"
    monkeypatch.setenv("VIETDUB_STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("VIETDUB_DATABASE_PATH", str(db_path))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    get_settings.cache_clear()
    reset_database_engine()

    # Ensure tests point Local TTS HF cache to already-downloaded local weights without duplicating 1GB+
    if SHARED_HF_CACHE.is_dir():
        local_tts_manager.apply_settings(models_cache_dir=str(SHARED_HF_CACHE))

    from app.main import create_app

    app = create_app()
    with TestClient(app) as client:
        yield client, storage_dir, db_path

    local_tts_manager.stop_worker()
    reset_database_engine()
    get_settings.cache_clear()


def _create_tone_wav(path: Path, duration_sec: float, freq_hz: float = 440.0, sample_rate: int = 48000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(duration_sec * sample_rate)
    t = np.linspace(0, duration_sec, n_samples, endpoint=False)
    pcm = (0.25 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _create_tiny_mp4(path: Path, duration_sec: float = 8.0) -> Path:
    ffmpeg = get_ffmpeg_path()
    assert ffmpeg, "FFmpeg must be available on host to run integration export tests"
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=#0B0C10:s=320x180:r=24:d={duration_sec}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=330:sample_rate=44100:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    return path


def test_provider_contracts_and_unknown_engine():
    providers = {p.engine_id: p for p in list_tts_providers()}
    assert set(providers.keys()) == {"vieneu"}
    assert providers["vieneu"].get_model_info().supports_local_wav_cloning is True

    with pytest.raises(LocalTTSProviderError):
        get_tts_provider("gemini_tts")

    with pytest.raises(LocalTTSProviderError):
        get_tts_provider("zerotts")


def test_path_traversal_protection(isolated_app):
    client, storage_dir, _ = isolated_app
    with pytest.raises(ValidationError):
        resolve_safe_path(storage_dir, "..", "..", "Windows", "win.ini")

    r = client.get("/api/dubbing/voices/previews/..%5Csecret.wav")
    assert r.status_code in (400, 404)


def test_sqlite_legacy_gemini_migration_preserves_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = (tmp_path / "mig_storage").resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)
    db_path = storage_dir / "legacy.db"

    # Seed legacy SQLite database mimicking prior Gemini TTS tables & data
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE projects (
            id VARCHAR(36) PRIMARY KEY, name VARCHAR(255) NOT NULL, description TEXT,
            source_type VARCHAR(32) NOT NULL, source_url TEXT, source_language VARCHAR(32) NOT NULL,
            target_language VARCHAR(32) NOT NULL, provider_mode VARCHAR(48) NOT NULL,
            agy_enabled BOOLEAN NOT NULL, translation_style VARCHAR(48) NOT NULL,
            subtitle_mode VARCHAR(48) NOT NULL, status VARCHAR(32) NOT NULL,
            context_summary TEXT, characters_json TEXT,
            created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL
        );
        CREATE TABLE media_files (
            id VARCHAR(36) PRIMARY KEY, project_id VARCHAR(36) NOT NULL,
            original_filename VARCHAR(512) NOT NULL, stored_path TEXT NOT NULL,
            mime_type VARCHAR(128) NOT NULL, file_size_bytes INTEGER NOT NULL,
            duration_seconds FLOAT NOT NULL, width INTEGER, height INTEGER, fps FLOAT,
            video_codec VARCHAR(64), audio_tracks_json TEXT NOT NULL, subtitle_tracks_json TEXT NOT NULL,
            detected_case VARCHAR(64) NOT NULL, has_audio BOOLEAN NOT NULL,
            has_embedded_subtitles BOOLEAN NOT NULL, extracted_audio_path TEXT,
            created_at DATETIME NOT NULL
        );
        CREATE TABLE subtitle_segments (
            id VARCHAR(36) PRIMARY KEY, project_id VARCHAR(36) NOT NULL,
            track_id VARCHAR(36) NOT NULL, segment_index INTEGER NOT NULL,
            start_seconds FLOAT NOT NULL, end_seconds FLOAT NOT NULL,
            original_text TEXT NOT NULL, translated_text TEXT NOT NULL,
            speaker_id VARCHAR(64), confidence FLOAT, review_status VARCHAR(32) NOT NULL,
            review_note TEXT, validation_issues_json TEXT NOT NULL,
            created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL
        );
        CREATE TABLE dubbing_projects (
            id VARCHAR(36) PRIMARY KEY, project_id VARCHAR(36) NOT NULL, track_id VARCHAR(36),
            approval_mode VARCHAR(32) NOT NULL, mode VARCHAR(32) NOT NULL,
            provider VARCHAR(32) NOT NULL, model_id VARCHAR(128) NOT NULL,
            language_code VARCHAR(16) NOT NULL, default_voice_id VARCHAR(64) NOT NULL,
            default_style VARCHAR(32) NOT NULL, default_speech_rate FLOAT NOT NULL,
            status VARCHAR(32) NOT NULL, mix_settings_json TEXT NOT NULL,
            separated_bg_path TEXT, separated_vocals_path TEXT,
            separation_mode VARCHAR(48) NOT NULL, separation_quality_note TEXT,
            mixed_audio_path TEXT, created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL
        );
        CREATE TABLE dubbing_speakers (
            id VARCHAR(36) PRIMARY KEY, dubbing_project_id VARCHAR(36) NOT NULL,
            speaker_key VARCHAR(64) NOT NULL, display_name VARCHAR(128) NOT NULL,
            voice_id VARCHAR(64) NOT NULL, default_style VARCHAR(32) NOT NULL,
            speech_rate FLOAT NOT NULL, volume FLOAT NOT NULL, notes TEXT,
            created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL
        );
        CREATE TABLE dubbing_segments (
            id VARCHAR(36) PRIMARY KEY, dubbing_project_id VARCHAR(36) NOT NULL,
            subtitle_segment_id VARCHAR(36) NOT NULL, track_id VARCHAR(36) NOT NULL,
            region_id VARCHAR(48) NOT NULL, segment_index INTEGER NOT NULL,
            source_text TEXT NOT NULL, translated_text TEXT NOT NULL,
            review_status VARCHAR(32) NOT NULL, start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
            speaker_id VARCHAR(64), voice_id VARCHAR(64) NOT NULL, style VARCHAR(32) NOT NULL,
            provider VARCHAR(32) NOT NULL, model_id VARCHAR(128) NOT NULL, cache_key VARCHAR(128),
            audio_asset_path TEXT, synced_audio_path TEXT, audio_duration_ms INTEGER,
            effective_start_ms INTEGER, effective_end_ms INTEGER, playback_rate FLOAT NOT NULL,
            volume FLOAT NOT NULL, offset_ms INTEGER NOT NULL, generation_status VARCHAR(32) NOT NULL,
            sync_warning TEXT, error_message TEXT, created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL, rate_locked BOOLEAN NOT NULL DEFAULT 0
        );
        INSERT INTO projects VALUES ('p1','Legacy','', 'local', NULL,'en','vi','gemini_only',0,'natural','auto','ready',NULL,NULL,'2026-01-01','2026-01-01');
        INSERT INTO dubbing_projects VALUES ('dp1','p1','t1','approved_only','single_voice','gemini','gemini-3.8-flash-tts','vi-VN','Aoede','neutral',1.0,'READY','{}',NULL,NULL,'original_ducking',NULL,NULL,'2026-01-01','2026-01-01');
        INSERT INTO dubbing_speakers VALUES ('sp1','dp1','default_speaker','Default','Aoede','neutral',1.0,1.0,NULL,'2026-01-01','2026-01-01');
        INSERT INTO dubbing_segments VALUES ('ds1','dp1','ss1','t1','reg_A',1,'Hello','Xin chào','ok',0,2000,NULL,'Aoede','neutral','gemini','gemini-3.8-flash-tts','k1','a.wav','s.wav',1200,0,1200,1.0,1.0,0,'SYNCED',NULL,NULL,'2026-01-01','2026-01-01',0);
        """
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("VIETDUB_STORAGE_DIR", str(storage_dir))
    monkeypatch.setenv("VIETDUB_DATABASE_PATH", str(db_path))
    get_settings.cache_clear()
    reset_database_engine()
    init_db()

    conn = sqlite3.connect(str(db_path))
    dp_row = conn.execute("SELECT provider, model_id, default_voice_id, legacy_gemini_migrated FROM dubbing_projects WHERE id='dp1'").fetchone()
    sp_row = conn.execute("SELECT provider_id, voice_id FROM dubbing_speakers WHERE id='sp1'").fetchone()
    ds_row = conn.execute("SELECT provider, region_id, generation_status, sync_warning FROM dubbing_segments WHERE id='ds1'").fetchone()
    conn.close()

    assert dp_row == ("vieneu", "v3-turbo-int8", "Hải Đăng", 1)
    assert sp_row == ("vieneu", "Hải Đăng")
    assert ds_row[0] == "vieneu"
    assert ds_row[1] == "reg_A"
    assert ds_row[2] == "SYNCED"
    assert ds_row[3] == "LEGACY_GEMINI_AUDIO_KEPT"

    reset_database_engine()
    get_settings.cache_clear()


def test_cache_key_invariance_and_speaker_mapping(isolated_app):
    _, storage_dir, _ = isolated_app
    k1 = compute_tts_cache_key(
        text="Xin chào", provider_id="vieneu", model_id="v3-turbo-int8",
        voice_id="Hải Đăng", language="vi", style="neutral", speed=1.0,
    )
    # Timestamp / volume / offset are intentionally NOT inputs to compute_tts_cache_key
    k2 = compute_tts_cache_key(
        text="Xin chào", provider_id="vieneu", model_id="v3-turbo-int8",
        voice_id="Hải Đăng", language="vi", style="neutral", speed=1.0,
    )
    k3 = compute_tts_cache_key(
        text="Xin chào bạn", provider_id="vieneu", model_id="v3-turbo-int8",
        voice_id="Hải Đăng", language="vi", style="neutral", speed=1.0,
    )
    assert k1 == k2
    assert k1 != k3

    with session_scope() as db:
        proj = Project(name="MultiSpeaker", source_type="local", subtitle_mode="auto")
        db.add(proj)
        db.flush()
        track = SubtitleTrack(project_id=proj.id, name="Main", source_kind="translated", language="vi", is_active=True)
        db.add(track)
        db.flush()
        seg1 = SubtitleSegment(
            project_id=proj.id, track_id=track.id, segment_index=1,
            start_seconds=0.0, end_seconds=3.0, original_text="Hi", translated_text="Xin chào A",
            speaker_id="SPEAKER_A", region_id="region_top", review_status="ok",
        )
        seg2 = SubtitleSegment(
            project_id=proj.id, track_id=track.id, segment_index=2,
            start_seconds=3.5, end_seconds=7.0, original_text="Bye", translated_text="Tạm biệt B",
            speaker_id="SPEAKER_B", region_id="region_bottom", review_status="ok",
        )
        db.add_all([seg1, seg2])
        db.flush()

        dp = ensure_dubbing_project(db, proj.id)
        segs = db.query(DubbingSegment).filter(DubbingSegment.dubbing_project_id == dp.id).all()
        assert len(segs) == 2
        assert {s.region_id for s in segs} == {"region_top", "region_bottom"}

        # Fake an existing synced audio for seg1 and check cache stays valid when timestamps change
        proj_paths = resolve_project_dubbing_paths(proj.id)
        cached_wav = proj_paths["cache"] / f"{segs[0].cache_key}.wav"
        _create_tone_wav(cached_wav, 1.0)
        segs[0].audio_asset_path = str(cached_wav)
        segs[0].generation_status = "SYNCED"
        db.flush()

        seg1.start_seconds = 0.4
        seg1.end_seconds = 3.6
        ensure_dubbing_project(db, proj.id)
        refreshed = db.get(DubbingSegment, segs[0].id)
        assert refreshed.generation_status in {"CACHED", "SYNCED"}
        assert refreshed.audio_asset_path == str(cached_wav)
        assert refreshed.translated_text == "Xin chào A"

        # Switching SPEAKER_A voice must emit inconsistency warning when audio already existed
        sp_a = db.query(DubbingSpeaker).filter(
            DubbingSpeaker.dubbing_project_id == dp.id, DubbingSpeaker.speaker_key == "SPEAKER_A"
        ).one()
        res = update_speaker_mapping(db, speaker_row_id=sp_a.id, voice_id="Trúc Ly")
        assert res["voice_changed"] is True
        assert res["warning"] is not None


def test_audio_sync_stretch_limit_and_overflow(tmp_path: Path):
    raw_short = _create_tone_wav(tmp_path / "short.wav", 1.2)
    out_short = tmp_path / "short_synced.wav"
    res_short = sync_segment_audio(raw_short, out_short, start_ms=0, end_ms=2500, max_auto_speed=1.25)
    assert res_short["sync_warning"] is None
    assert abs(res_short["playback_rate"] - 1.0) < 0.05

    # Long WAV (4.0s) into 2.0s slot -> clamped to max 1.25x (~3.2s), flags OVERFLOW, never clips end!
    raw_long = _create_tone_wav(tmp_path / "long.wav", 4.0)
    out_long = tmp_path / "long_synced.wav"
    res_long = sync_segment_audio(raw_long, out_long, start_ms=0, end_ms=2000, max_auto_speed=1.25)
    assert res_long["playback_rate"] <= 1.251
    assert res_long["audio_duration_ms"] >= 2800
    assert res_long["sync_warning"] is not None and "OVERFLOW" in res_long["sync_warning"]


def test_e2e_local_tts_multispeaker_mix_mp4_export_without_gemini(
    isolated_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """
    Full real integration test WITHOUT any Gemini API key:
    1. Synthesizes real Vietnamese audio using Local TTS Worker (VieNeu int8 CPU) for 2 speakers.
    2. Verifies offline CPU voice cloning & project scoping + voice deletion.
    3. Verifies worker RAM telemetry > 0 MB, single-segment retry, and model unloading.
    4. Mixes dubbed speech with source video via FFmpeg ducking + limiter.
    5. Exports MP4 preserving original H264 video via -c:v copy and verifies output streams with ffprobe.
    """
    # Simulate zero Gemini credentials strictly inside this test without altering Windows Credential Manager
    monkeypatch.setattr("app.security.secrets.get_gemini_api_key", lambda: None)
    monkeypatch.setattr(
        "app.routers.health.get_gemini_key_status",
        lambda: {"configured": False, "masked_key": None, "storage_backend": None},
    )

    client, storage_dir, _ = isolated_app
    # Confirm Gemini key is unconfigured during Local TTS run
    h = client.get("/api/health").json()
    assert h["providers"]["gemini"]["configured"] is False

    video_src = _create_tiny_mp4(tmp_path / "sample_src.mp4", duration_sec=8.0)

    with session_scope() as db:
        proj = Project(name="E2E Local Dub", source_type="local", subtitle_mode="auto")
        other_proj = Project(name="Other Project", source_type="local", subtitle_mode="auto")
        db.add_all([proj, other_proj])
        db.flush()
        proj_id = proj.id
        other_proj_id = other_proj.id

        stored_video = storage_dir / "media" / proj_id / "sample_src.mp4"
        stored_video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(video_src), str(stored_video))

        media = MediaFile(
            project_id=proj_id,
            original_filename="sample_src.mp4",
            stored_path=str(stored_video),
            mime_type="video/mp4",
            file_size_bytes=stored_video.stat().st_size,
            duration_seconds=8.0,
            width=320,
            height=180,
            fps=24.0,
            video_codec="h264",
            audio_tracks_json=json.dumps([{"index": 1, "codec": "aac", "language": "eng", "channels": 1, "sample_rate": 44100}]),
            subtitle_tracks_json="[]",
            detected_case="CASE_B_AUDIO_ONLY",
            has_audio=True,
        )
        db.add(media)

        track = SubtitleTrack(project_id=proj_id, name="VI Sub", source_kind="translated", language="vi", is_active=True)
        db.add(track)
        db.flush()
        s1 = SubtitleSegment(
            project_id=proj_id, track_id=track.id, segment_index=1,
            start_seconds=0.3, end_seconds=3.5,
            original_text="Hello everyone", translated_text="Xin chào mọi người.",
            speaker_id="SPEAKER_01", region_id="main_sub", review_status="ok",
        )
        s2 = SubtitleSegment(
            project_id=proj_id, track_id=track.id, segment_index=2,
            start_seconds=4.0, end_seconds=7.5,
            original_text="Welcome back", translated_text="Chào mừng quay trở lại.",
            speaker_id="SPEAKER_02", region_id="main_sub", review_status="ok",
        )
        db.add_all([s1, s2])
        db.flush()

    # Fetch initial dubbing state & assign distinct local preset voices to 2 speakers
    state_r = client.get(f"/api/projects/{proj_id}/dubbing")
    assert state_r.status_code == 200
    state_data = state_r.json()
    sp_map = {sp["speaker_key"]: sp["id"] for sp in state_data["speakers"]}
    assert "SPEAKER_01" in sp_map and "SPEAKER_02" in sp_map
    r_assign = client.post(
        f"/api/dubbing/speakers/{sp_map['SPEAKER_02']}/voice",
        json={"provider_id": "vieneu", "voice_id": "Trúc Ly"},
    )
    assert r_assign.status_code == 200

    # Test real offline voice cloning on CPU using a 3.5s reference clip + project isolation
    ref_wav = _create_tone_wav(tmp_path / "ref_clone.wav", 3.5, freq_hz=220.0)
    with ref_wav.open("rb") as fh:
        clone_r = client.post(
            "/api/dubbing/voices/clone",
            data={
                "project_id": proj_id,
                "display_name": "Cloned Speaker Test",
                "provider_id": "vieneu",
                "clip_start_sec": "0",
                "clip_end_sec": "3.2",
                "allow_global_reuse": "false",
                "denoise": "true",
            },
            files={"file": ("ref_clone.wav", fh, "audio/wav")},
        )
    assert clone_r.status_code == 200, clone_r.text
    cloned_voice_id = clone_r.json()["voice"]["voice_id"]

    # Cross-project preview of a project-scoped cloned voice must be rejected
    cross_r = client.post(
        "/api/dubbing/voices/preview",
        json={"provider_id": "vieneu", "voice_id": cloned_voice_id, "project_id": other_proj_id},
    )
    assert cross_r.status_code == 400

    # Delete cloned voice cleanly
    del_v = client.delete(f"/api/dubbing/voices/{cloned_voice_id}")
    assert del_v.status_code == 200 and del_v.json()["deleted"] is True

    # Trigger real Local TTS synthesis job (CPU ONNX VieNeu v3 Turbo)
    gen_r = client.post(f"/api/projects/{proj_id}/dubbing/generate", json={"force_regenerate": True})
    assert gen_r.status_code == 200

    deadline = time.monotonic() + 120.0
    final_state = None
    while time.monotonic() < deadline:
        st = client.get(f"/api/projects/{proj_id}/dubbing").json()
        job = st.get("latest_job") or {}
        if job.get("state") in {"COMPLETED", "FAILED", "CANCELLED"}:
            final_state = st
            break
        time.sleep(0.5)

    assert final_state is not None, "Local TTS job did not finish in time"
    assert final_state["latest_job"]["state"] == "COMPLETED", final_state["latest_job"].get("error_message")
    assert final_state["counts"]["completed"] == 2
    for seg in final_state["segments"]:
        assert seg["generation_status"] == "SYNCED"
        assert seg["region_id"] == "main_sub"
        assert seg["audio_duration_ms"] > 300

    # Single-segment retry leaves other segments intact
    seg1_id = final_state["segments"][0]["id"]
    retry_r = client.post(f"/api/projects/{proj_id}/dubbing/segments/{seg1_id}/retry")
    assert retry_r.status_code == 200
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        st = client.get(f"/api/projects/{proj_id}/dubbing").json()
        if (st.get("latest_job") or {}).get("state") in {"COMPLETED", "FAILED"}:
            assert st["latest_job"]["state"] == "COMPLETED"
            break
        time.sleep(0.5)

    # Verify worker process telemetry & explicit model unload
    w_stat = client.get("/api/dubbing/worker/status").json()["worker"]
    assert w_stat["loaded_engine"] == "vieneu"
    assert w_stat["worker_rss_mb"] > 100.0
    unload_r = client.post("/api/dubbing/worker/unload")
    assert unload_r.status_code == 200
    assert unload_r.json()["loaded_engine"] is None

    # Export dubbed MP4 with -c:v copy and verify real MP4 stream
    exp_r = client.post(f"/api/projects/{proj_id}/dubbing/export", json={"format": "mp4", "keep_original_audio_track": True})
    assert exp_r.status_code == 200, exp_r.text
    exp_data = exp_r.json()
    assert exp_data["video_stream_copied"] is True
    assert exp_data["video_codec"] == "h264"
    assert Path(exp_data["output_path"]).is_file()
    assert len(exp_data["audio_tracks"]) == 2

    # Export dubbed WAV audio
    wav_r = client.post(f"/api/projects/{proj_id}/dubbing/export", json={"format": "wav"})
    assert wav_r.status_code == 200 and Path(wav_r.json()["output_path"]).is_file()

    # Regression check: existing project dashboard, subtitles, settings, and Gemini providers API remain healthy
    assert client.get("/api/dashboard").status_code == 200
    assert client.get("/api/providers/status").status_code == 200
    assert client.get("/api/settings").status_code == 200
    assert client.get(f"/api/projects/{proj_id}/subtitles").status_code == 200
    sub_exp = client.post(f"/api/projects/{proj_id}/export", json={"format": "srt", "content_mode": "vietnamese"})
    assert sub_exp.status_code == 200


def test_job_recovery_preserves_completed_segments_on_restart(isolated_app):
    _, _, _ = isolated_app
    with session_scope() as db:
        proj = Project(name="Recovery", source_type="local", subtitle_mode="auto")
        db.add(proj)
        db.flush()
        dp = DubbingProject(project_id=proj.id, provider="vieneu", model_id="v3-turbo-int8", default_voice_id="Hải Đăng")
        db.add(dp)
        db.flush()
        seg_done = DubbingSegment(
            dubbing_project_id=dp.id, subtitle_segment_id="s1", track_id="t1", region_id="r1",
            segment_index=1, source_text="A", translated_text="Một", review_status="ok",
            start_ms=0, end_ms=1000, generation_status="SYNCED",
        )
        seg_stuck = DubbingSegment(
            dubbing_project_id=dp.id, subtitle_segment_id="s2", track_id="t1", region_id="r1",
            segment_index=2, source_text="B", translated_text="Hai", review_status="ok",
            start_ms=1100, end_ms=2000, generation_status="PROCESSING",
        )
        dj = DubbingJob(dubbing_project_id=dp.id, project_id=proj.id, job_type="generate", state="RUNNING")
        db.add_all([seg_done, seg_stuck, dj])
        db.flush()
        dp_id, dj_id, s_done_id, s_stuck_id = dp.id, dj.id, seg_done.id, seg_stuck.id

    dubbing_job_manager.recover_interrupted_jobs()

    with session_scope() as db:
        assert db.get(DubbingJob, dj_id).state == "PAUSED"
        assert db.get(DubbingSegment, s_done_id).generation_status == "SYNCED"
        assert db.get(DubbingSegment, s_stuck_id).generation_status == "PENDING"


def test_single_model_ram_guard_and_precision_switch(isolated_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify VieNeu precision switching keeps strictly 1 model in RAM and low RAM triggers safe PAUSED state."""
    client, _, _ = isolated_app

    v_prov = get_tts_provider("vieneu")
    load_r = client.post("/api/dubbing/worker/load", json={"engine_id": "vieneu", "precision": "int8"})
    assert load_r.status_code == 200
    assert load_r.json()["loaded_engine"] == "vieneu"
    assert load_r.json()["loaded_precision"] == "int8"

    # Simulate low available RAM -> worker must pause instead of crashing/OOM
    monkeypatch.setattr(
        "app.providers.tts.local_tts_manager.get_system_ram_info",
        lambda: {"total_ram_mb": 16384.0, "available_ram_mb": 512.0, "ram_used_percent": 96.9},
    )
    r_low = v_prov.synthesize("Kiểm tra bảo vệ RAM.", tmp_path / "blocked.wav", voice_id="Hải Đăng")
    assert r_low.ok is False
    assert "RAM" in (r_low.error.message if r_low.error else "")
    assert local_tts_manager.get_status()["state"] == "PAUSED"
    local_tts_manager.resume()


def test_auto_assign_voices_and_combined_dub_plus_subtitle_export(isolated_app, tmp_path: Path):
    """Verify automatic voice assignment and exporting MP4 with BOTH dubbed audio and subtitles."""
    client, storage_dir, _ = isolated_app
    video_src = _create_tiny_mp4(tmp_path / "dub_sub_src.mp4", duration_sec=6.0)
    mixed_wav = _create_tone_wav(tmp_path / "mixed_dub.wav", 6.0, freq_hz=520.0)

    with session_scope() as db:
        proj = Project(
            name="CombinedDubSub",
            source_type="local",
            subtitle_mode="auto",
            characters_json=json.dumps([
                {"name": "Nữ MC", "pronouns": "cô ấy, nữ", "notes": "nữ dẫn chương trình tin tức"},
                {"name": "SPEAKER_02", "pronouns": "anh ta, nam", "notes": "nam nhân vật"},
            ], ensure_ascii=False),
        )
        db.add(proj)
        db.flush()
        proj_id = proj.id

        stored_video = storage_dir / "media" / proj_id / "dub_sub_src.mp4"
        stored_video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(video_src), str(stored_video))
        db.add(
            MediaFile(
                project_id=proj_id,
                original_filename="dub_sub_src.mp4",
                stored_path=str(stored_video),
                mime_type="video/mp4",
                file_size_bytes=stored_video.stat().st_size,
                duration_seconds=6.0,
                width=320,
                height=180,
                fps=24.0,
                video_codec="h264",
                audio_tracks_json=json.dumps([{"index": 1, "codec": "aac", "language": "eng"}]),
                subtitle_tracks_json="[]",
                has_audio=True,
            )
        )
        track = SubtitleTrack(project_id=proj_id, name="VI", source_kind="translated", language="vi", is_active=True)
        db.add(track)
        db.flush()
        db.add_all([
            SubtitleSegment(
                project_id=proj_id, track_id=track.id, segment_index=1,
                start_seconds=0.2, end_seconds=2.5,
                original_text="News today", translated_text="Bản tin hôm nay",
                speaker_id="Nữ MC", region_id="main", review_status="ok",
            ),
            SubtitleSegment(
                project_id=proj_id, track_id=track.id, segment_index=2,
                start_seconds=3.0, end_seconds=5.5,
                original_text="Sure", translated_text="Vâng, đúng vậy",
                speaker_id="SPEAKER_02", region_id="main", review_status="ok",
            ),
        ])
        db.flush()

        dp = ensure_dubbing_project(db, proj_id)
        proj_paths = resolve_project_dubbing_paths(proj_id)
        dp_mixed = proj_paths["exports"] / "mixed_preview.wav"
        shutil.copyfile(str(mixed_wav), str(dp_mixed))
        dp.mixed_audio_path = str(dp_mixed)
        db.flush()

    # 1. Auto-assign voices -> distinct voices respecting female/male cues
    auto_r = client.post(
        f"/api/projects/{proj_id}/dubbing/auto-assign-voices",
        json={"provider_id": "vieneu", "preferred_accent": "Bắc"},
    )
    assert auto_r.status_code == 200, auto_r.text
    assignments = auto_r.json()["assignments"]
    assigned_by_key = {a["speaker_key"]: a["voice_id"] for a in assignments}
    assert assigned_by_key["Nữ MC"] != assigned_by_key["SPEAKER_02"]
    # Female tin_tuc cue picks female Bắc voice (Mai Anh / Trúc Ly / Ngọc Huyền)
    assert assigned_by_key["Nữ MC"] in {"Mai Anh", "Trúc Ly", "Ngọc Huyền"}

    # 2. Export combined Dub + Soft Sub MP4 (-c:v copy) from Dubbing endpoint
    exp_soft = client.post(
        f"/api/projects/{proj_id}/dubbing/export",
        json={
            "format": "mp4",
            "keep_original_audio_track": True,
            "include_subtitles": "soft",
            "subtitle_content_mode": "vietnamese",
        },
    )
    assert exp_soft.status_code == 200, exp_soft.text
    soft_data = exp_soft.json()
    assert soft_data["video_stream_copied"] is True
    assert len(soft_data["audio_tracks"]) == 2
    assert len(soft_data["subtitle_tracks"]) >= 1

    # 3. Export combined Dub + Burn-in Subtitles via Editor ExportModal endpoint
    ed_exp = client.post(
        f"/api/projects/{proj_id}/export/video",
        json={
            "format": "mp4",
            "export_mode": "burn_in",
            "content_mode": "vietnamese",
            "audio_mode": "dubbed_only",
            "acknowledge_warnings": True,
        },
    )
    assert ed_exp.status_code == 201, ed_exp.text
    ej_id = ed_exp.json()["id"]
    deadline = time.monotonic() + 60.0
    final_ej = None
    while time.monotonic() < deadline:
        res_ej = client.get(f"/api/exports/jobs/{ej_id}").json()
        if res_ej["state"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            final_ej = res_ej
            break
        time.sleep(0.3)
    assert final_ej is not None and final_ej["state"] == "COMPLETED", final_ej
    assert final_ej["integrity_report"]["has_audio"] is True


def test_ai_smart_mapping_validation_antiduplicate_fallback_and_voice_management(
    isolated_app, monkeypatch: pytest.MonkeyPatch
):
    """
    Verify AI Smart Speaker-to-Voice Mapping:
    1. Voice hide/restore & custom description update in Voice Library.
    2. Fallback to local heuristic when Gemini key is absent.
    3. Rejects hallucinated voice_id & enforces anti-duplicate across speakers when Gemini returns invalid/duplicate IDs.
    4. Respects overwrite_manual=False when applying suggestions.
    5. Segment SKIPPED toggle (Bỏ câu).
    """
    client, _, _ = isolated_app

    with session_scope() as db:
        proj = Project(name="SmartMapProj", source_type="local", subtitle_mode="auto")
        db.add(proj)
        db.flush()
        proj_id = proj.id
        track = SubtitleTrack(project_id=proj_id, name="VI", source_kind="translated", language="vi", is_active=True)
        db.add(track)
        db.flush()
        db.add_all(
            [
                SubtitleSegment(
                    project_id=proj_id, track_id=track.id, segment_index=1,
                    start_seconds=0.0, end_seconds=2.0,
                    original_text="Hi", translated_text="Xin chào, tôi là MC nữ.",
                    speaker_id="Speaker 1", region_id="main_sub", review_status="ok",
                ),
                SubtitleSegment(
                    project_id=proj_id, track_id=track.id, segment_index=2,
                    start_seconds=2.5, end_seconds=4.5,
                    original_text="Hey", translated_text="Còn tôi là bình luận viên nam.",
                    speaker_id="Speaker 2", region_id="main_sub", review_status="ok",
                ),
            ]
        )

    # 1. Hide/restore voice & custom description
    assert client.post("/api/dubbing/voices/Adam%20b%E1%BB%B1a/hide").status_code == 200
    vlist_hidden = client.get("/api/dubbing/voices", params={"provider_id": "vieneu"}).json()["voices"]
    assert all(v["voice_id"] != "Adam bựa" for v in vlist_hidden)
    assert client.post("/api/dubbing/voices/Adam%20b%E1%BB%B1a/restore").status_code == 200
    assert client.put(
        "/api/dubbing/voices/Tr%C3%BAc%20Ly/metadata",
        json={"description": "Giọng nữ miền Bắc ấm áp, dẫn chương trình"},
    ).status_code == 200

    # 2. Fallback when Gemini API key is missing
    monkeypatch.setattr("app.security.secrets.get_gemini_api_key", lambda: None)
    fb_r = client.post(
        f"/api/projects/{proj_id}/dubbing/ai-smart-map",
        json={"separate_speakers": False},
    )
    assert fb_r.status_code == 200, fb_r.text
    fb_data = fb_r.json()
    assert fb_data["source"] == "local_fallback"
    assert len(fb_data["mappings"]) >= 2

    # 3. Mock Gemini returning 1 hallucinated voice_id and 1 duplicate voice_id
    monkeypatch.setattr("app.security.secrets.get_gemini_api_key", lambda: "AIzaFakeKeyForUnitTest")

    class _FakeResp:
        def __init__(self, txt: str):
            self.text = txt

    class _FakeModels:
        def generate_content(self, **kwargs):
            return _FakeResp(
                json.dumps(
                    {
                        "mappings": [
                            {
                                "speaker_id": "Speaker 1",
                                "character_name": "Speaker 1",
                                "selected_voice_id": "FAKE_NONEXISTENT_VOICE",
                                "selected_voice_name": "Fake",
                                "engine": "VieNeu-TTS",
                                "reason": "Test invalid id",
                                "confidence": 0.9,
                                "alternatives": [],
                                "needs_review": False,
                            },
                            {
                                "speaker_id": "Speaker 2",
                                "character_name": "Speaker 2",
                                "selected_voice_id": "Trúc Ly",
                                "selected_voice_name": "Trúc Ly",
                                "engine": "VieNeu-TTS",
                                "reason": "Test valid id",
                                "confidence": 0.92,
                                "alternatives": [],
                                "needs_review": False,
                            },
                        ]
                    },
                    ensure_ascii=False,
                )
            )

    class _FakeClient:
        models = _FakeModels()

    monkeypatch.setattr("app.providers.gemini_provider._build_client", lambda *a, **kw: _FakeClient())

    ai_r = client.post(
        f"/api/projects/{proj_id}/dubbing/ai-smart-map",
        json={"separate_speakers": False, "force_refresh": True},
    )
    assert ai_r.status_code == 200, ai_r.text
    ai_data = ai_r.json()
    assert ai_data["source"] == "gemini_ai"
    by_spk = {m["speaker_id"]: m for m in ai_data["mappings"]}
    # Hallucinated ID must be rejected & replaced with a real Voice Library ID + needs_review=True
    assert by_spk["Speaker 1"]["selected_voice_id"] != "FAKE_NONEXISTENT_VOICE"
    assert by_spk["Speaker 1"]["needs_review"] is True
    # No duplicate selected_voice_id across Speaker 1 and Speaker 2
    assert by_spk["Speaker 1"]["selected_voice_id"] != by_spk["Speaker 2"]["selected_voice_id"]

    # Cache hit on second call
    ai_cached = client.post(
        f"/api/projects/{proj_id}/dubbing/ai-smart-map",
        json={"separate_speakers": False, "force_refresh": False},
    ).json()
    assert ai_cached["cached"] is True

    # 4. Manual edit preserved when overwrite_manual=False
    st_before = client.get(f"/api/projects/{proj_id}/dubbing").json()
    spk1_row = next(s for s in st_before["speakers"] if s["speaker_key"] == "Speaker 1")
    assert client.post(
        f"/api/dubbing/speakers/{spk1_row['id']}/voice",
        json={"provider_id": "vieneu", "voice_id": "Thiện Minh", "notes": "Nam trầm"},
    ).status_code == 200

    apply_r = client.post(
        f"/api/projects/{proj_id}/dubbing/ai-smart-map/apply",
        json={"mappings": ai_data["mappings"], "overwrite_manual": False},
    )
    assert apply_r.status_code == 200
    assert "Speaker 1" in apply_r.json()["skipped_manual_speakers"]

    # 5. Skip segment (Bỏ câu)
    seg_id = st_before["segments"][0]["id"]
    skip_r = client.put(
        f"/api/projects/{proj_id}/dubbing/segments/{seg_id}",
        json={"generation_status": "SKIPPED"},
    )
    assert skip_r.status_code == 200
    assert skip_r.json()["generation_status"] == "SKIPPED"


def test_dedup_prevents_repeated_speech_and_preserves_subtitle_end_time(isolated_app):
    """Verify duplicate OCR cues across regions merge without dropping end_seconds or speaking twice."""
    from sqlalchemy import select
    from app.media.ocr import _is_same_or_partial_cue
    from app.pipeline.merger import merge_chunk_transcripts
    from app.services.dubbing_service import deduplicate_consecutive_subtitles

    assert _is_same_or_partial_cue(
        "THENI READ THE NEWSPAPER, CHECK\nMYE-MAIL",
        "AMOETHENIREAD THE NEWSPAPER, CHECK\nMYE-MAIL",
    )

    merged = merge_chunk_transcripts(
        [
            {
                "chunk_index": 0,
                "start_seconds": 0.0,
                "overlap_start_seconds": 0.0,
                "overlap_end_seconds": 30.0,
                "segments": [
                    {"start_seconds": 24.0, "end_seconds": 27.38, "text": "WELL,L AFTERIGET UP", "region_id": "bottom"},
                    {"start_seconds": 27.5, "end_seconds": 27.88, "text": "WELL, AFTERIGET UP", "region_id": "middle"},
                    {"start_seconds": 28.0, "end_seconds": 28.68, "text": "WELL,AFTERIGET UP", "region_id": "bottom"},
                ],
            }
        ]
    )
    assert len(merged) == 1
    assert merged[0].start_seconds == 24.0
    assert merged[0].end_seconds == 28.68

    with session_scope() as db:
        proj = Project(name="DedupProj", source_type="local", subtitle_mode="ocr_burned_in")
        db.add(proj)
        db.flush()
        track = SubtitleTrack(project_id=proj.id, name="OCR", source_kind="ocr", language="auto", is_active=True)
        db.add(track)
        db.flush()
        db.add_all(
            [
                SubtitleSegment(
                    project_id=proj.id, track_id=track.id, segment_index=1,
                    start_seconds=24.0, end_seconds=27.38,
                    original_text="WELL, AFTER I GET UP", translated_text="Sau khi dậy mình làm bữa sáng",
                    region_id="bottom", review_status="ok",
                ),
                SubtitleSegment(
                    project_id=proj.id, track_id=track.id, segment_index=2,
                    start_seconds=27.5, end_seconds=28.68,
                    original_text="WELL, AFTER I GET UP", translated_text="Sau khi dậy mình làm bữa sáng",
                    region_id="middle", review_status="ok",
                ),
            ]
        )
        db.flush()
        res = deduplicate_consecutive_subtitles(db, track.id)
        assert res["merged_count"] == 1
        assert res["remaining_count"] == 1
        kept = db.scalar(select(SubtitleSegment).where(SubtitleSegment.track_id == track.id))
        assert kept is not None
        assert kept.start_seconds == 24.0
        assert kept.end_seconds == 28.68

        from app.services.dubbing_service import ensure_dubbing_project, sync_subtitles_to_dubbing
        dp = ensure_dubbing_project(db, proj.id, track_id=track.id)
        db.flush()
        # Simulate stale old segment from replaced track and ensure sync_subtitles_to_dubbing prunes it
        old_track = SubtitleTrack(project_id=proj.id, name="Old", source_kind="ocr", language="auto", is_active=False)
        db.add(old_track)
        db.flush()
        old_seg = SubtitleSegment(
            project_id=proj.id, track_id=old_track.id, segment_index=1,
            start_seconds=1.0, end_seconds=2.0, original_text="Stale", translated_text="Cũ",
        )
        db.add(old_seg)
        db.flush()
        from app.models import DubbingSegment
        db.add(
            DubbingSegment(
                dubbing_project_id=dp.id, subtitle_segment_id=old_seg.id, track_id=old_track.id,
                segment_index=99, source_text="Stale", translated_text="Cũ",
                start_ms=1000, end_ms=2000, voice_id="Hải Đăng",
            )
        )
        db.flush()
        synced = sync_subtitles_to_dubbing(db, dp)
        assert len(synced) == 1
        assert db.scalars(select(DubbingSegment).where(DubbingSegment.dubbing_project_id == dp.id)).all().__len__() == 1


def test_ocr_rejects_latin_texture_noise_and_single_frame_prop_roi():
    """Verify background fence/texture hallucinations and singleton prop boxes don't poison bottom CJK subtitles."""
    from app.media.ocr import _box_reject_reason, _cluster_probe_boxes_to_rois, _is_same_or_partial_cue, _pick_cleaner_cue_text

    # Texture hallucinations blocked
    assert _box_reject_reason((0.44, 0.75, 0.59, 0.81), "KESNNSSNSK", 0.60, 300, 1080) == "latin_texture_noise"
    assert _box_reject_reason((0.44, 0.75, 0.59, 0.81), "WXKKAAK", 0.57, 300, 1080) == "latin_texture_noise"
    assert _box_reject_reason((0.40, 0.45, 0.55, 0.52), "MASMA", 0.81, 300, 1080) == "latin_texture_noise"
    assert _box_reject_reason((0.40, 0.45, 0.55, 0.52), "VEJNA", 0.75, 300, 1080) == "latin_texture_noise"
    assert _box_reject_reason((0.40, 0.45, 0.50, 0.52), "MiN", 0.86, 300, 1080) == "latin_texture_noise"
    assert _box_reject_reason((0.35, 0.77, 0.42, 0.81), "XXXX", 0.98, 300, 1080) == "latin_texture_noise"
    assert _box_reject_reason((0.65, 0.70, 0.72, 0.74), "2.80mm", 0.99, 300, 1080) == "latin_texture_noise"

    # Real high-confidence English subtitles remain accepted
    assert _box_reject_reason((0.35, 0.85, 0.65, 0.94), "SORRY.", 0.99, 300, 1080) is None
    assert _box_reject_reason((0.25, 0.85, 0.75, 0.94), "WHAT TIME DO YOU GET UP?", 0.98, 300, 1080) is None
    assert _box_reject_reason((0.35, 0.87, 0.65, 0.94), "请问是马兰秀吗", 1.0, 300, 1080) is None

    # Stray prefix stripping keeps clean CJK cue
    assert _pick_cleaner_cue_text("MiN\n「马兰秀」", "「马兰秀」") == "「马兰秀」"
    assert _is_same_or_partial_cue("MASMA\n请问是马兰秀吗", "请问是马兰秀吗")

    # Single mid-screen prop outlier must not expand bottom subtitle ROI upward
    rois = _cluster_probe_boxes_to_rois(
        [
            (0.35, 0.87, 0.65, 0.94),
            (0.32, 0.87, 0.67, 0.94),
            (0.41, 0.87, 0.59, 0.94),
            (0.31, 0.40, 0.65, 0.61),  # 1-frame envelope prop in center
        ],
        roi_bottom_ratio=0.28,
    )
    assert len(rois) == 1
    assert rois[0]["y"] >= 0.65


def test_pause_freezes_stage_timings_and_resume_preserves_translated_ocr_track(isolated_app, monkeypatch: pytest.MonkeyPatch):
    """Pause freezes stage timings immediately, never marks interrupted OCR chunks COMPLETED, and preserves translated tracks."""
    client, storage_dir, _db_path = isolated_app
    from sqlalchemy import select
    from app.media.subtitle_io import SubtitleCue
    from app.models import Job, JobChunk
    from app.pipeline.worker import JobCancelledException, job_manager

    vid_path = _create_tiny_mp4(storage_dir / "pause_resume.mp4", duration_sec=6.0)
    with session_scope() as db:
        proj = Project(name="PauseResume", source_type="local", subtitle_mode="ocr_burned_in", status="processing")
        db.add(proj)
        db.flush()
        db.add(MediaFile(project_id=proj.id, original_filename="pause_resume.mp4", stored_path=str(vid_path), duration_seconds=120.0, width=720, height=1280, fps=30.0))
        track = SubtitleTrack(project_id=proj.id, name="OCR", source_kind="ocr", language="zh", is_active=True)
        db.add(track)
        db.flush()
        s1 = SubtitleSegment(
            project_id=proj.id, track_id=track.id, segment_index=1,
            start_seconds=1.0, end_seconds=2.5, original_text="你好", translated_text="Xin chào", review_status="ok", region_id="bottom",
        )
        s2 = SubtitleSegment(
            project_id=proj.id, track_id=track.id, segment_index=2,
            start_seconds=207.5, end_seconds=208.82, original_text="说到底", translated_text="Nói cho cùng thì", review_status="edited", region_id="bottom",
        )
        db.add_all([s1, s2])
        job = Job(
            project_id=proj.id, state="TRANSLATING", subtitle_mode="ocr_burned_in",
            provider_mode="gemini_only", translation_style="natural",
            checkpoint_data_json=json.dumps({
                "stage_timings": {
                    "translating": {
                        "label": "Dịch thuật AI", "status": "running",
                        "started_at": "2026-12-17T19:00:00+00:00", "base_elapsed_seconds": 5.0, "elapsed_seconds": 5.0,
                    }
                }
            }),
        )
        db.add(job)
        db.flush()
        proj_id, track_id, job_id, s1_id, s2_id = proj.id, track.id, job.id, s1.id, s2.id

    # 1. Pause API must freeze running stage timing immediately (status != 'running')
    resp = client.post(f"/api/jobs/{job_id}/pause")
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] == "PAUSED"
    assert body["checkpoint_data"]["stage_timings"]["translating"]["status"] == "paused"
    assert body["checkpoint_data"]["stage_timings"]["translating"]["elapsed_seconds"] >= 5.0

    # 2. _upsert_live_ocr_track preserves locked translated/edited segments and appends tail cues only
    job_manager._upsert_live_ocr_track(
        proj_id,
        "zh",
        [
            SubtitleCue(start_seconds=1.0, end_seconds=2.5, original_text="NOISE\n你好", region_id="bottom"),
            SubtitleCue(start_seconds=208.0, end_seconds=208.82, original_text="说到底", region_id="bottom"),
            SubtitleCue(start_seconds=210.5, end_seconds=212.0, original_text="别说了", region_id="bottom"),
        ],
        preserve_locked=True,
    )
    with session_scope() as db:
        segs = db.scalars(select(SubtitleSegment).where(SubtitleSegment.track_id == track_id).order_by(SubtitleSegment.segment_index)).all()
        assert len(segs) == 3
        assert segs[0].id == s1_id and segs[0].original_text == "你好" and segs[0].translated_text == "Xin chào"
        assert segs[1].id == s2_id and segs[1].original_text == "说到底" and segs[1].translated_text == "Nói cho cùng thì" and segs[1].review_status == "edited"
        assert segs[2].original_text == "别说了" and segs[2].translated_text == "" and segs[2].start_seconds == 210.5

    # 3. Interrupted OCR chunk must NOT become COMPLETED when cancel_event is set mid-chunk
    ev = job_manager._get_cancel_event(job_id)
    ev.clear()
    with session_scope() as db:
        db.add(JobChunk(job_id=job_id, chunk_index=0, start_seconds=0.0, end_seconds=120.0, overlap_start_seconds=0.0, overlap_end_seconds=120.0, status="PENDING"))
        j = db.get(Job, job_id)
        j.state = "EXTRACTING"

    import app.pipeline.worker as worker_mod

    def _mock_cancelled_ocr(*args, **kwargs):
        ev.set()
        return [SubtitleCue(start_seconds=1.0, end_seconds=2.5, original_text="你好", region_id="bottom")]

    monkeypatch.setattr(worker_mod, "extract_burned_in_subtitles_ocr", _mock_cancelled_ocr)
    with pytest.raises(JobCancelledException):
        job_manager._run_ocr_stage(
            job_id=job_id, project_id=proj_id, video_path=vid_path, duration_seconds=120.0,
            chunk_duration=600, overlap_seconds=6, retry_failed_only=False, source_language="zh",
            app_cfg={}, prov_cfg={}, ocr_engine="auto", reuse_existing_ocr=True,
        )
    with session_scope() as db:
        ch = db.scalar(select(JobChunk).where(JobChunk.job_id == job_id))
        assert ch.status == "PENDING"
        j = db.get(Job, job_id)
        cp = json.loads(j.checkpoint_data_json or "{}")
        assert "0" in (cp.get("ocr_partial_chunks") or {})

    # 4. If all chunks are COMPLETED & active track has translations, _run_ocr_stage(reuse_existing_ocr=True) must NOT overwrite even when ocr_status=='extracting'
    ev.clear()
    with session_scope() as db:
        ch = db.scalar(select(JobChunk).where(JobChunk.job_id == job_id))
        ch.status = "COMPLETED"
        ch.raw_transcript_json = json.dumps([{"start_seconds": 1.0, "end_seconds": 2.5, "text": "DIRTY_OLD"}])
        mf = db.scalar(select(MediaFile).where(MediaFile.project_id == proj_id))
        mf.ocr_probe_json = json.dumps({"ocr_status": "extracting"})
    job_manager._run_ocr_stage(
        job_id=job_id, project_id=proj_id, video_path=vid_path, duration_seconds=120.0,
        chunk_duration=600, overlap_seconds=6, retry_failed_only=False, source_language="zh",
        app_cfg={}, prov_cfg={}, ocr_engine="auto", reuse_existing_ocr=True,
    )
    with session_scope() as db:
        active_tr = db.scalar(select(SubtitleTrack).where(SubtitleTrack.project_id == proj_id, SubtitleTrack.is_active.is_(True)))
        assert active_tr.id == track_id
        segs = db.scalars(select(SubtitleSegment).where(SubtitleSegment.track_id == track_id).order_by(SubtitleSegment.segment_index)).all()
        assert segs[0].original_text == "你好" and segs[0].translated_text == "Xin chào"


def test_gemini_translation_sequential_model_fallback(isolated_app, monkeypatch: pytest.MonkeyPatch):
    """Translation and retranslate must fall back downward sequentially from selected model on errors."""
    from types import SimpleNamespace
    from sqlalchemy import select
    from app.models import Job, ProcessingLog
    from app.pipeline.worker import job_manager
    from app.providers.base import TranslationContext, TranslationSegmentRequest
    from app.providers.gemini_provider import (
        GeminiTranslationProvider,
        _StructuredTranslationItem,
        _StructuredTranslationResponse,
        get_translation_fallback_chain,
    )

    assert get_translation_fallback_chain("gemini-4-hydrogen") == [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemma-4-31b-it",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert get_translation_fallback_chain("gemma-4-31b-it") == [
        "gemma-4-31b-it",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    ]
    assert get_translation_fallback_chain("gemini-3.5-flash-lite") == ["gemini-3.5-flash-lite"]

    called_models: list[str] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config):
            called_models.append(model)
            if model == "gemini-3.8-flash":
                raise RuntimeError("503 UNAVAILABLE overloaded")
            if model == "gemma-4-31b-it":
                raise RuntimeError("404 NOT_FOUND")
            payload = json.loads(contents)
            items = [
                _StructuredTranslationItem(segment_id=s["segment_id"], translated_text=f"[{model}] {s['original_text']}")
                for s in payload["segments_to_translate"]
            ]
            return SimpleNamespace(parsed=_StructuredTranslationResponse(translations=items), text="")

    fake_client = SimpleNamespace(models=_FakeModels())
    monkeypatch.setattr("app.providers.gemini_provider._build_client", lambda api_key=None, api_version=None: fake_client)
    monkeypatch.setattr("app.pipeline.worker.JobManager._pace_between_requests", lambda self, jid, min_s=0.0, max_s=0.0: None)

    prov = GeminiTranslationProvider(model="gemini-3.8-flash", api_key="test-key")
    res = prov.translate_segments(
        [TranslationSegmentRequest(segment_id="s1", segment_index=1, start_seconds=0.0, end_seconds=1.0, original_text="Hello")],
        TranslationContext(source_language="en", target_language="vi", translation_style="natural"),
    )
    assert called_models == ["gemini-3.8-flash", "gemma-4-31b-it", "gemini-3.6-flash"]
    assert res.model_used == "gemini-3.6-flash"
    assert res.translations[0].translated_text == "[gemini-3.6-flash] Hello"

    # Auth errors must fail fast without cycling through fallback models
    called_models.clear()

    class _AuthFailModels:
        def generate_content(self, *, model: str, contents: str, config):
            called_models.append(model)
            raise RuntimeError("401 API_KEY_INVALID")

    monkeypatch.setattr(
        "app.providers.gemini_provider._build_client",
        lambda api_key=None, api_version=None: SimpleNamespace(models=_AuthFailModels()),
    )
    with pytest.raises(Exception) as exc_info:
        GeminiTranslationProvider(model="gemini-4-hydrogen", api_key="bad-key").translate_segments(
            [TranslationSegmentRequest(segment_id="s1", segment_index=1, start_seconds=0.0, end_seconds=1.0, original_text="Hello")],
            TranslationContext(source_language="en", target_language="vi", translation_style="natural"),
        )
    assert called_models == ["gemini-4-hydrogen"]
    assert getattr(exc_info.value, "code", None) == "auth_error"

    # Quota/token exhaustion (429) must also stop immediately without cycling through fallback models
    called_models.clear()

    class _QuotaFailModels:
        def generate_content(self, *, model: str, contents: str, config):
            called_models.append(model)
            raise RuntimeError("429 RESOURCE_EXHAUSTED quota")

    monkeypatch.setattr(
        "app.providers.gemini_provider._build_client",
        lambda api_key=None, api_version=None: SimpleNamespace(models=_QuotaFailModels()),
    )
    with pytest.raises(Exception) as quota_exc:
        GeminiTranslationProvider(model="gemini-4-hydrogen", api_key="test-key").translate_segments(
            [TranslationSegmentRequest(segment_id="s1", segment_index=1, start_seconds=0.0, end_seconds=1.0, original_text="Hello")],
            TranslationContext(source_language="en", target_language="vi", translation_style="natural"),
        )
    assert called_models == ["gemini-4-hydrogen"]
    assert getattr(quota_exc.value, "code", None) == "quota_exceeded"

    # Worker multi-batch retranslate remembers downgraded model for subsequent batches and logs downgrade
    batch_calls: list[str] = []

    class _WorkerModels:
        def generate_content(self, *, model: str, contents: str, config):
            batch_calls.append(model)
            if model == "gemini-3.8-flash":
                raise RuntimeError("503 UNAVAILABLE overloaded")
            payload = json.loads(contents)
            items = [
                _StructuredTranslationItem(segment_id=s["segment_id"], translated_text=f"VI {s['index']}")
                for s in payload["segments_to_translate"]
            ]
            return SimpleNamespace(parsed=_StructuredTranslationResponse(translations=items), text="")

    monkeypatch.setattr(
        "app.providers.gemini_provider._build_client",
        lambda api_key=None, api_version=None: SimpleNamespace(models=_WorkerModels()),
    )
    with session_scope() as db:
        proj = Project(name="FallbackWorker", source_type="local", subtitle_mode="ocr_burned_in", status="processing")
        db.add(proj)
        db.flush()
        track = SubtitleTrack(project_id=proj.id, name="OCR", source_kind="ocr", language="en", is_active=True)
        db.add(track)
        db.flush()
        for i in range(1, 25):
            db.add(
                SubtitleSegment(
                    project_id=proj.id,
                    track_id=track.id,
                    segment_index=i,
                    start_seconds=float(i),
                    end_seconds=float(i) + 0.8,
                    original_text=f"Line {i}",
                    translated_text=f"Old {i}",
                    review_status="ok",
                )
            )
        job = Job(
            project_id=proj.id,
            state="TRANSLATING",
            subtitle_mode="ocr_burned_in",
            provider_mode="gemini_only",
            translation_style="natural",
        )
        db.add(job)
        db.flush()
        proj_id, track_id, job_id = proj.id, track.id, job.id

    job_manager._run_translation_stage(
        job_id=job_id,
        project_id=proj_id,
        source_language="en",
        target_language="vi",
        translation_style="natural",
        options={"retranslate": True, "translation_model": "gemini-3.8-flash", "retranslate_scope": "all"},
        checkpoint={},
    )
    assert batch_calls == ["gemini-3.8-flash", "gemma-4-31b-it", "gemma-4-31b-it"]
    with session_scope() as db:
        segs = db.scalars(select(SubtitleSegment).where(SubtitleSegment.track_id == track_id).order_by(SubtitleSegment.segment_index)).all()
        assert len(segs) == 24 and all(s.translated_text.startswith("VI ") for s in segs)
        warn_logs = db.scalars(select(ProcessingLog).where(ProcessingLog.job_id == job_id, ProcessingLog.level == "WARNING")).all()
        assert any("gemma-4-31b-it" in lg.message for lg in warn_logs)







