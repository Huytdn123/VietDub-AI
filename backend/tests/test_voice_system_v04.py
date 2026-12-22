"""Comprehensive tests for v0.4: Single/Multi Mode Isolation & Local Smart Voice Selection."""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.database import init_db, reset_database_engine, session_scope
from app.main import app
from app.models import (
    DubbingSegment,
    DubbingSpeaker,
    Project,
    SubtitleSegment,
    SubtitleTrack,
    TTSVoice,
)
from app.providers.tts.voice_registry import (
    delete_cloned_voice,
    list_all_voices,
    update_voice_metadata,
)
from app.services.dubbing_mode_service import (
    clear_mode_synced_audio,
    ensure_mode_segment_states,
    get_mode_mixed_path,
    get_voice_usage_report,
    resolve_mode_paths,
    set_mode_mixed_path,
)
from app.services.dubbing_service import (
    _voice_latent_signature,
    build_dubbing_state_payload,
    compute_tts_cache_key,
    ensure_dubbing_project,
)
from app.services.prosody_service import parse_segment_prosody, prosody_cache_signature
from app.services.speaker_service import confirm_speaker_voice, set_segment_voice_override
from app.services.voice_recommender import (
    _score_voice_for_speaker,
    analyze_transcript_hints,
    build_speaker_acoustic_profile,
    recommend_voices_for_project,
)


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_root = tmp_path / "storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    db_file = storage_root / "vietdub.db"
    monkeypatch.setenv("VIETDUB_STORAGE_DIR", str(storage_root))
    monkeypatch.setenv("VIETDUB_DATABASE_PATH", str(db_file))
    get_settings.cache_clear()
    reset_database_engine()
    init_db()
    yield {"root": storage_root, "db": db_file}
    reset_database_engine()
    get_settings.cache_clear()


def _seed_project_with_subs(db, *, lines=None):
    pid = str(uuid.uuid4())
    proj = Project(
        id=pid,
        name="Test v0.4",
        source_type="local",
        source_language="zh",
        target_language="vi",
        provider_mode="gemini_only",
        translation_style="natural",
        subtitle_mode="translated",
        status="READY",
    )
    db.add(proj)
    db.flush()
    track = SubtitleTrack(project_id=pid, name="Sub", source_kind="ocr", language="zh", is_active=True)
    db.add(track)
    db.flush()
    texts = lines or [
        "Xin chào mọi người, hôm nay trời thật đẹp.",
        "Tôi nghĩ chúng ta nên xuất phát ngay bây giờ.",
        "Không sao đâu, em luôn tin tưởng anh.",
    ]
    sub_ids = []
    for idx, t in enumerate(texts, start=1):
        seg = SubtitleSegment(
            project_id=pid,
            track_id=track.id,
            segment_index=idx,
            start_seconds=float((idx - 1) * 3),
            end_seconds=float(idx * 3 - 0.5),
            original_text=f"原文{idx}",
            translated_text=t,
            review_status="approved",
        )
        db.add(seg)
        db.flush()
        sub_ids.append(seg.id)
    return pid, track.id, sub_ids


def test_mode_isolation_states_paths_and_clear(isolated_env):
    with session_scope() as db:
        pid, _tid, sub_ids = _seed_project_with_subs(db)
        dp = ensure_dubbing_project(db, pid)
        s_paths = resolve_mode_paths(pid, "single_voice")
        m_paths = resolve_mode_paths(pid, "multi_speaker")
        assert s_paths["segments"] != m_paths["segments"]
        assert s_paths["mixed_m4a"].name == "mixed_single.m4a"
        assert m_paths["mixed_m4a"].name == "mixed_multi.m4a"
        assert s_paths["cache"] == m_paths["cache"]

        fake_synced = s_paths["segments"] / f"synced_{sub_ids[0]}.wav"
        fake_synced.write_bytes(b"RIFF" + b"\x00" * 100)
        fake_mixed = s_paths["mixed_m4a"]
        fake_mixed.write_bytes(b"M4A" + b"\x00" * 100)
        set_mode_mixed_path(dp, "single_voice", fake_mixed)

        s_states = ensure_mode_segment_states(
            db, dp, "single_voice",
            compute_cache_key_fn=compute_tts_cache_key,
            voice_latent_sig_fn=_voice_latent_signature,
            parse_prosody_fn=parse_segment_prosody,
            prosody_sig_fn=prosody_cache_signature,
        )
        s_states[sub_ids[0]].generation_status = "SYNCED"
        s_states[sub_ids[0]].synced_audio_path = str(fake_synced)
        db.flush()

        single_payload = build_dubbing_state_payload(db, dp, mode="single_voice")
        multi_payload = build_dubbing_state_payload(db, dp, mode="multi_speaker")

        assert single_payload["counts"]["completed"] == 1
        assert single_payload["dubbing_project"]["mixed_audio_available"] is True
        assert multi_payload["counts"]["completed"] == 0
        assert multi_payload["dubbing_project"]["mixed_audio_available"] is False
        assert get_mode_mixed_path(dp, "single_voice") == fake_mixed
        assert get_mode_mixed_path(dp, "multi_speaker") is None

        shared_cache = s_paths["cache"] / "shared_test.wav"
        shared_cache.write_bytes(b"RIFF" + b"\x00" * 120)
        res = clear_mode_synced_audio(db, dp, "single_voice")
        assert res["removed_files"] == 1
        assert res["shared_cache_preserved"] is True
        assert shared_cache.is_file()
        assert not fake_synced.is_file()


def test_export_rejects_missing_mode_strictly(isolated_env):
    with session_scope() as db:
        pid, _tid, _ = _seed_project_with_subs(db)
        dp = ensure_dubbing_project(db, pid)
        s_paths = resolve_mode_paths(pid, "single_voice")
        s_paths["mixed_m4a"].write_bytes(b"M4A" + b"\x00" * 100)
        set_mode_mixed_path(dp, "single_voice", s_paths["mixed_m4a"])

    client = TestClient(app)
    r_multi = client.post(
        f"/api/projects/{pid}/dubbing/export",
        json={"mode": "multi_speaker", "format": "m4a"},
    )
    assert r_multi.status_code == 400
    assert "Đa giọng" in r_multi.json()["detail"]

    r_stream = client.get(f"/api/projects/{pid}/dubbing/mixed-audio?mode=multi_speaker")
    assert r_stream.status_code == 404


def test_tts_cache_key_isolation():
    base = compute_tts_cache_key(
        text="Xin chào", provider_id="vieneu", model_id="v3-turbo-int8",
        voice_id="Hải Đăng", language="vi-VN", style="neutral", speed=1.0,
    )
    same = compute_tts_cache_key(
        text="Xin chào", provider_id="vieneu", model_id="v3-turbo-int8",
        voice_id="Hải Đăng", language="vi-VN", style="neutral", speed=1.0,
    )
    diff_voice = compute_tts_cache_key(
        text="Xin chào", provider_id="vieneu", model_id="v3-turbo-int8",
        voice_id="Trúc Ly", language="vi-VN", style="neutral", speed=1.0,
    )
    diff_style = compute_tts_cache_key(
        text="Xin chào", provider_id="vieneu", model_id="v3-turbo-int8",
        voice_id="Hải Đăng", language="vi-VN", style="cheerful", speed=1.0,
    )
    diff_speed = compute_tts_cache_key(
        text="Xin chào", provider_id="vieneu", model_id="v3-turbo-int8",
        voice_id="Hải Đăng", language="vi-VN", style="neutral", speed=1.15,
    )
    assert base == same
    assert base != diff_voice
    assert base != diff_style
    assert base != diff_speed


def test_voice_registry_metadata_and_clone_delete_guard(isolated_env):
    with session_scope() as db:
        pid, _tid, _ = _seed_project_with_subs(db)
        dp = ensure_dubbing_project(db, pid)
        clone = TTSVoice(
            voice_id="clone_test_01",
            provider_id="vieneu",
            display_name="Giọng Clone Test",
            gender="female",
            language="vi",
            voice_type="CLONED",
            project_id=pid,
            allow_global_reuse=True,
            metadata_json=json.dumps({
                "age_group": "elderly",
                "voice_tone": ["warm", "low"],
                "style": ["storytelling"],
                "description": "Giọng bà lão ấm áp",
            }, ensure_ascii=False),
        )
        db.add(clone)
        db.flush()

        sp = DubbingSpeaker(
            dubbing_project_id=dp.id,
            speaker_uuid=str(uuid.uuid4()),
            speaker_key="SPEAKER_00",
            display_name="Bà ngoại",
            voice_id="clone_test_01",
            is_auto_detected=True,
        )
        db.add(sp)
        db.flush()

        res = list_all_voices(db, project_id=pid, include_presets=True)
        found = next((v for v in res["voices"] if v["voice_id"] == "clone_test_01"), None)
        assert found is not None
        assert found["is_custom"] is True
        assert found["age_group"] == "elderly"
        assert "storytelling" in found["style"]

        update_voice_metadata(db, "clone_test_01", age_group="middle_aged", style=["gentle"])
        res2 = list_all_voices(db, project_id=pid, include_presets=True)
        found2 = next(v for v in res2["voices"] if v["voice_id"] == "clone_test_01")
        assert found2["age_group"] == "middle_aged"
        assert "gentle" in found2["style"]

        usage = get_voice_usage_report(db, "clone_test_01")
        assert usage["in_use"] is True
        blocked = delete_cloned_voice(db, "clone_test_01", force=False)
        assert blocked["deleted"] is False
        assert blocked["requires_confirmation"] is True

        forced = delete_cloned_voice(db, "clone_test_01", force=True)
        assert forced["deleted"] is True
        assert db.get(DubbingSpeaker, sp.id).voice_id == "Hải Đăng"


def test_transcript_hints_distinguishes_addressee_vs_self():
    lines = [
        "Ông quên mất cháu vẫn còn ở trên này à?",
        "Cháu chỉ muốn giúp một tay thôi.",
    ]
    hints = analyze_transcript_hints(lines)
    assert hints["gender_hint"] != "male"
    assert hints["age_hint"] != "elderly"

    f_lines = [
        "Chị nghĩ chúng ta nên đi sớm.",
        "Chị đã chuẩn bị xong hết rồi.",
        "Chị sẽ gọi lại cho em sau.",
    ]
    f_hints = analyze_transcript_hints(f_lines)
    assert f_hints["gender_hint"] == "female"


def test_smart_voice_recommender_no_accent_no_age_from_f0_and_respects_locks(isolated_env, monkeypatch):
    with session_scope() as db:
        pid, _tid, sub_ids = _seed_project_with_subs(db, lines=[
            "Anh đã chờ em rất lâu rồi.",
            "Anh không muốn mất em thêm lần nào nữa.",
            "Mọi chuyện rồi sẽ ổn thôi.",
            "Chị nghĩ chúng ta cần bình tĩnh lại.",
            "Chị sẽ đi cùng mọi người.",
            "Không cần lo lắng đâu.",
        ])
        dp = ensure_dubbing_project(db, pid)

        u1, u2 = str(uuid.uuid4()), str(uuid.uuid4())
        sp1 = DubbingSpeaker(
            dubbing_project_id=dp.id, speaker_uuid=u1, speaker_key="SPEAKER_01",
            display_name="Nhân vật 1", voice_id="Hải Đăng", f0_median_hz=115.0,
            turn_count=6, total_speech_seconds=20.0, is_auto_detected=True, voice_locked=False,
        )
        sp2 = DubbingSpeaker(
            dubbing_project_id=dp.id, speaker_uuid=u2, speaker_key="SPEAKER_02",
            display_name="Nhân vật 2", voice_id="Trúc Ly", f0_median_hz=220.0,
            turn_count=5, total_speech_seconds=16.0, is_auto_detected=True, voice_locked=True,
        )
        db.add_all([sp1, sp2])
        db.flush()

        segs = db.query(DubbingSegment).filter(DubbingSegment.dubbing_project_id == dp.id).order_by(DubbingSegment.segment_index).all()
        for i, g in enumerate(segs):
            g.speaker_uuid = u1 if i < 3 else u2
            g.speaker_id = "SPEAKER_01" if i < 3 else "SPEAKER_02"
        segs[0].voice_override_id = "Thiện Minh"
        db.flush()

        prof = build_speaker_acoustic_profile(None, [], [("Xin chào", 1.0)], fallback_f0_hz=115.0)
        assert prof["age_from_f0"] is False
        assert prof["pitch_band"] == "low"

        fake_voices = [
            {"voice_id": "V_Bac_M", "display_name": "Nam Bắc", "gender": "male", "age_group": "unknown", "accent": "Bắc", "voice_tone": ["low"], "style": ["natural"], "is_disabled": False},
            {"voice_id": "V_Nam_M", "display_name": "Nam Nam", "gender": "male", "age_group": "unknown", "accent": "Nam", "voice_tone": ["low"], "style": ["natural"], "is_disabled": False},
            {"voice_id": "V_Bac_F", "display_name": "Nữ Bắc", "gender": "female", "age_group": "unknown", "accent": "Bắc", "voice_tone": ["high"], "style": ["natural"], "is_disabled": False},
            {"voice_id": "V_Trung_F", "display_name": "Nữ Trung", "gender": "female", "age_group": "unknown", "accent": "Trung", "voice_tone": ["high"], "style": ["natural"], "is_disabled": False},
        ]
        monkeypatch.setattr(
            "app.services.voice_recommender.list_all_voices",
            lambda *a, **kw: {"voices": fake_voices, "warnings": []},
        )
        s_bac, _ = _score_voice_for_speaker(
            fake_voices[0], prof, {"gender_hint": "male", "gender_confidence": 0.6, "age_hint": "unknown", "style_hints": []},
            is_primary=True, primary_used_voices=set(), all_used_voices=set(), default_voice_id="OTHER",
        )
        s_nam, _ = _score_voice_for_speaker(
            fake_voices[1], prof, {"gender_hint": "male", "gender_confidence": 0.6, "age_hint": "unknown", "style_hints": []},
            is_primary=True, primary_used_voices=set(), all_used_voices=set(), default_voice_id="OTHER",
        )
        assert s_bac == s_nam

        rec_res = recommend_voices_for_project(db, pid, apply_to_unlocked=True)
        assert rec_res["accent_scoring_used"] is False
        assert rec_res["age_inferred_from_f0"] is False
        assert db.get(DubbingSpeaker, sp2.id).voice_id == "Trúc Ly"
        assert db.get(DubbingSegment, segs[0].id).voice_override_id == "Thiện Minh"

        confirm_speaker_voice(db, pid, u1, "V_Nam_M")
        assert db.get(DubbingSpeaker, sp1.id).voice_id == "V_Nam_M"
        set_segment_voice_override(db, pid, sub_ids[1], "V_Bac_F")
        assert db.get(DubbingSegment, segs[1].id).voice_override_id == "V_Bac_F"


def test_switching_mode_never_overwrites_locked_or_multi_speaker_voices(isolated_env):
    """Regression test: toggling single_voice must NOT overwrite locked or multi-speaker voices/progress."""
    with session_scope() as db:
        pid, _tid, sub_ids = _seed_project_with_subs(db)
        dp = ensure_dubbing_project(db, pid)
        u1 = str(uuid.uuid4())
        sp1 = DubbingSpeaker(
            dubbing_project_id=dp.id, speaker_uuid=u1, speaker_key="SPEAKER_09",
            display_name="Người nói 09", voice_id="Thiện Minh",
            is_auto_detected=True, voice_locked=True,
        )
        db.add(sp1)
        db.flush()
        seg = db.query(DubbingSegment).filter(DubbingSegment.subtitle_segment_id == sub_ids[0]).first()
        seg.speaker_uuid = u1
        seg.speaker_id = "SPEAKER_09"
        db.flush()
        m_paths = resolve_mode_paths(pid, "multi_speaker")
        fake_wav = m_paths["segments"] / f"synced_{seg.id}.wav"
        fake_wav.write_bytes(b"RIFF" + b"\x00" * 100)
        st_map = ensure_mode_segment_states(
            db, dp, "multi_speaker",
            compute_cache_key_fn=compute_tts_cache_key,
            voice_latent_sig_fn=_voice_latent_signature,
            parse_prosody_fn=parse_segment_prosody,
            prosody_sig_fn=prosody_cache_signature,
        )
        st_map[sub_ids[0]].generation_status = "SYNCED"
        st_map[sub_ids[0]].synced_audio_path = str(fake_wav)
        db.flush()

    client = TestClient(app)
    r1 = client.put(f"/api/projects/{pid}/dubbing/settings", json={"mode": "single_voice"})
    assert r1.status_code == 200
    r2 = client.put(f"/api/projects/{pid}/dubbing/settings", json={"mode": "multi_speaker"})
    assert r2.status_code == 200
    data = r2.json()
    spk09 = next(s for s in data["speakers"] if s["speaker_key"] == "SPEAKER_09")
    assert spk09["voice_id"] == "Thiện Minh"
    assert spk09["voice_locked"] is True
    assert data["mode_summaries"]["multi_speaker"]["counts"]["completed"] == 1
