"""Comprehensive tests for Audio-Only Speaker Diarization, UUID Correction Memory, Voice Priority & Migration."""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.database import close_database_cleanly, init_db, reset_database_engine, session_scope
from app.models import (
    DubbingProject,
    DubbingSegment,
    DubbingSpeaker,
    Project,
    SpeakerEmbedding,
    SpeakerSegment,
    SubtitleSegment,
    SubtitleTrack,
)
from app.services.dubbing_service import ensure_dubbing_project, sync_subtitles_to_dubbing
from app.services.speaker_engine import (
    _match_clusters_to_existing_uuids,
    check_speaker_models,
    deserialize_embedding,
    map_turns_to_subtitles,
    serialize_embedding,
)
from app.services.speaker_service import (
    assign_segment_speaker,
    build_speaker_state_payload,
    merge_speakers,
    migrate_legacy_character_corrections,
    persist_diarization_result,
    rename_speaker,
    resolve_effective_voice,
    set_segment_voice_override,
    set_speaker_voice,
    split_speaker,
    undo_last_correction,
)


@pytest.fixture()
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "storage")
    monkeypatch.setattr(settings, "database_path", tmp_path / "test_speakers.db")
    reset_database_engine()
    init_db()
    yield tmp_path
    close_database_cleanly()


def _seed_project(db, n_cues: int = 4) -> tuple[str, str, list[str]]:
    proj = Project(id=str(uuid.uuid4()), name="Test Audio Speaker")
    db.add(proj)
    db.flush()
    track = SubtitleTrack(id=str(uuid.uuid4()), project_id=proj.id, name="Test Track", is_active=True)
    db.add(track)
    db.flush()
    sub_ids: list[str] = []
    for i in range(n_cues):
        seg = SubtitleSegment(
            id=str(uuid.uuid4()),
            project_id=proj.id,
            track_id=track.id,
            segment_index=i + 1,
            start_seconds=i * 3.0,
            end_seconds=i * 3.0 + 2.2,
            original_text=f"你好 {i + 1}",
            translated_text=f"Xin chào câu {i + 1}",
        )
        db.add(seg)
        sub_ids.append(seg.id)
    db.flush()
    ensure_dubbing_project(db, proj.id)
    return proj.id, track.id, sub_ids


def _make_fake_diar(uuid_a: str, uuid_b: str, emb_a: np.ndarray, emb_b: np.ndarray) -> dict:
    t1, t2, t3, t4 = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    return {
        "engine": "sherpa_onnx_pyannote_seg3_campplus_zh_en",
        "duration_seconds": 12.0,
        "cluster_threshold": 0.78,
        "speakers": [
            {"speaker_uuid": uuid_a, "speaker_key": "SPEAKER_00", "turn_count": 2, "total_speech_seconds": 4.4, "embedding_cohesion": 0.92, "confidence": 0.91, "f0_median_hz": 120.0, "pitch_band": "low", "vocal_group": "male_like", "vocal_group_confidence": 0.80, "status": "auto_accepted"},
            {"speaker_uuid": uuid_b, "speaker_key": "SPEAKER_01", "turn_count": 1, "total_speech_seconds": 2.2, "embedding_cohesion": 0.88, "confidence": 0.85, "f0_median_hz": 230.0, "pitch_band": "high", "vocal_group": "female_like", "vocal_group_confidence": 0.78, "status": "auto_accepted"},
        ],
        "segments": [
            {"id": t1, "speaker_uuid": uuid_a, "speaker_id": "SPEAKER_00", "start_time": 0.0, "end_time": 2.2, "duration_seconds": 2.2, "confidence": 0.92, "embedding_id": "e1", "rms_energy": 0.06, "f0_hz": 118.0, "is_anchor": True, "is_overlap": False, "status": "auto_accepted"},
            {"id": t2, "speaker_uuid": uuid_a, "speaker_id": "SPEAKER_00", "start_time": 3.0, "end_time": 5.2, "duration_seconds": 2.2, "confidence": 0.90, "embedding_id": "e2", "rms_energy": 0.05, "f0_hz": 122.0, "is_anchor": True, "is_overlap": False, "status": "auto_accepted"},
            {"id": t3, "speaker_uuid": uuid_b, "speaker_id": "SPEAKER_01", "start_time": 6.0, "end_time": 8.2, "duration_seconds": 2.2, "confidence": 0.89, "embedding_id": "e3", "rms_energy": 0.05, "f0_hz": 230.0, "is_anchor": True, "is_overlap": False, "status": "auto_accepted"},
            # Tiny/noisy ambiguous turn (never forced onto a speaker!)
            {"id": t4, "speaker_uuid": None, "speaker_id": None, "start_time": 9.0, "end_time": 9.2, "duration_seconds": 0.2, "confidence": 0.15, "embedding_id": None, "rms_energy": 0.005, "f0_hz": None, "is_anchor": False, "is_overlap": False, "status": "ambiguous"},
        ],
        "embeddings": [
            {"id": "e1", "speaker_uuid": uuid_a, "segment_id": t1, "start_time": 0.0, "end_time": 2.2, "duration_seconds": 2.2, "rms_energy": 0.06, "quality_score": 0.9, "is_anchor": True, "embedding_blob": serialize_embedding(emb_a), "embedding_dim": len(emb_a)},
            {"id": "e2", "speaker_uuid": uuid_a, "segment_id": t2, "start_time": 3.0, "end_time": 5.2, "duration_seconds": 2.2, "rms_energy": 0.05, "quality_score": 0.88, "is_anchor": True, "embedding_blob": serialize_embedding(emb_a), "embedding_dim": len(emb_a)},
            {"id": "e3", "speaker_uuid": uuid_b, "segment_id": t3, "start_time": 6.0, "end_time": 8.2, "duration_seconds": 2.2, "rms_energy": 0.05, "quality_score": 0.87, "is_anchor": True, "embedding_blob": serialize_embedding(emb_b), "embedding_dim": len(emb_b)},
        ],
        "stats": {"speakers_found": 2, "turns_total": 4, "ambiguous_turns": 1},
    }


def test_uuid_embedding_rerun_matching_never_uses_label_order():
    rng = np.random.default_rng(42)
    vec_a = rng.standard_normal(192).astype(np.float32); vec_a /= np.linalg.norm(vec_a)
    vec_b = rng.standard_normal(192).astype(np.float32); vec_b /= np.linalg.norm(vec_b)
    vec_c = rng.standard_normal(192).astype(np.float32); vec_c /= np.linalg.norm(vec_c)

    # Deliberately SWAP labels: SPEAKER_00 is now vec_b, SPEAKER_01 is now vec_a, SPEAKER_02 is brand new vec_c!
    matched, sims = _match_clusters_to_existing_uuids(
        new_clusters={"SPEAKER_00": [vec_b], "SPEAKER_01": [vec_a], "SPEAKER_02": [vec_c]},
        existing_anchors={"uuid-A": [vec_a], "uuid-B": [vec_b]},
    )
    assert matched["SPEAKER_00"] == "uuid-B"
    assert matched["SPEAKER_01"] == "uuid-A"
    assert "SPEAKER_02" not in matched
    assert sims["SPEAKER_00"] > 0.99


def test_embedding_roundtrip_and_ambiguous_subtitle_mapping():
    rng = np.random.default_rng(7)
    v = rng.standard_normal(192).astype(np.float32)
    v2 = deserialize_embedding(serialize_embedding(v))
    assert np.isclose(np.linalg.norm(v2), 1.0, atol=1e-5)

    turns = [
        {"id": "t1", "speaker_uuid": "u1", "speaker_id": "SPEAKER_00", "start_time": 1.0, "end_time": 3.0, "confidence": 0.9, "is_overlap": False},
        {"id": "t2", "speaker_uuid": "u2", "speaker_id": "SPEAKER_01", "start_time": 2.0, "end_time": 4.0, "confidence": 0.9, "is_overlap": True},
    ]
    cues = [
        {"id": "c1", "start_seconds": 1.0, "end_seconds": 1.8},   # clear u1
        {"id": "c2", "start_seconds": 2.0, "end_seconds": 3.0},   # 50/50 overlap -> must stay ambiguous!
        {"id": "c3", "start_seconds": 10.0, "end_seconds": 12.0}, # no speech -> must stay ambiguous!
    ]
    mapped = {m["subtitle_segment_id"]: m for m in map_turns_to_subtitles(turns, cues)}
    assert mapped["c1"]["speaker_uuid"] == "u1"
    assert mapped["c2"]["speaker_uuid"] is None and mapped["c2"]["status"] == "ambiguous"
    assert mapped["c3"]["speaker_uuid"] is None and mapped["c3"]["status"] == "ambiguous"


def test_corrections_rename_voice_override_merge_split_undo_and_rerun(isolated_db: Path):
    rng = np.random.default_rng(1)
    emb_a = rng.standard_normal(192).astype(np.float32); emb_a /= np.linalg.norm(emb_a)
    emb_b = rng.standard_normal(192).astype(np.float32); emb_b /= np.linalg.norm(emb_b)
    uid_a, uid_b = str(uuid.uuid4()), str(uuid.uuid4())

    with session_scope() as db:
        proj_id, _tid, sub_ids = _seed_project(db, n_cues=4)
        dp = db.query(DubbingProject).filter_by(project_id=proj_id).one()
        pstats = persist_diarization_result(db, dp, _make_fake_diar(uid_a, uid_b, emb_a, emb_b))
        assert pstats["assigned_cues"] == 3
        assert pstats["ambiguous_cues"] == 1  # cue #4 untouched & marked ambiguous!

        # 1. Rename
        st = rename_speaker(db, proj_id, uid_a, "Thầy Minh")
        assert next(s["display_name"] for s in st["speakers"] if s["speaker_uuid"] == uid_a) == "Thầy Minh"

        # 2. Voice assignment + per-sentence override priority!
        set_speaker_voice(db, proj_id, uid_a, voice_id="Hải Đăng")
        set_segment_voice_override(db, proj_id, sub_ids[0], "Trúc Ly")
        # Changing speaker voice MUST keep sub_ids[0] override intact!
        set_speaker_voice(db, proj_id, uid_a, voice_id="Thái Sơn")
        seg0 = db.query(DubbingSegment).filter_by(subtitle_segment_id=sub_ids[0]).one()
        seg1 = db.query(DubbingSegment).filter_by(subtitle_segment_id=sub_ids[1]).one()
        assert seg0.voice_id == "Trúc Ly" and seg0.voice_override_id == "Trúc Ly"
        assert seg1.voice_id == "Thái Sơn" and seg1.voice_override_id is None

        # Verify sync_subtitles_to_dubbing NEVER drops override or alters translation text!
        sync_subtitles_to_dubbing(db, dp)
        assert seg0.voice_id == "Trúc Ly"
        assert seg0.translated_text == "Xin chào câu 1"

        # 3. Merge preserves voice override! (SPEAKER_00 narrator is always reserved, so 2 remain: SPEAKER_00 + uid_b)
        st_m = merge_speakers(db, proj_id, uid_a, uid_b)
        assert len(st_m["speakers"]) == 2
        assert seg0.voice_override_id == "Trúc Ly"
        assert seg0.voice_id == "Trúc Ly"
        assert seg0.speaker_uuid == uid_b

        # 4. Undo merge restores speakers cleanly!
        st_u = undo_last_correction(db, proj_id)
        assert len(st_u["speakers"]) == 3
        assert seg0.speaker_uuid == uid_a

        # 5. Split creates new speaker UUID with a DISTINCT unused voice + undo restores!
        prev_voices = {s["voice_id"] for s in st_u["speakers"]}
        st_sp = split_speaker(db, proj_id, uid_a, [sub_ids[1]], new_display_name="Khách mời", new_voice_id="Ngọc Trân")
        assert len(st_sp["speakers"]) == 4
        guest = next(s for s in st_sp["speakers"] if s["display_name"] == "Khách mời")
        assert seg1.speaker_uuid == guest["speaker_uuid"]
        assert seg1.voice_id == guest["voice_id"]
        if "Ngọc Trân" in prev_voices:
            assert guest["voice_id"] not in prev_voices  # auto-picked unused voice!
        else:
            assert guest["voice_id"] == "Ngọc Trân"
        st_u2 = undo_last_correction(db, proj_id)
        assert len(st_u2["speakers"]) == 3
        assert seg1.speaker_uuid == uid_a

        # 6. Assign ambiguous cue #4 manually then mark ambiguous again
        assign_segment_speaker(db, proj_id, sub_ids[3], uid_b)
        seg3 = db.query(DubbingSegment).filter_by(subtitle_segment_id=sub_ids[3]).one()
        assert seg3.speaker_uuid == uid_b and seg3.diarization_status == "manual"
        assign_segment_speaker(db, proj_id, sub_ids[3], None)
        assert seg3.speaker_uuid is None and seg3.diarization_status == "ambiguous"

        # 7. Re-run diarization preserves UUID-keyed rename & voice override!
        persist_diarization_result(db, dp, _make_fake_diar(uid_a, uid_b, emb_a, emb_b))
        sp_a_after = db.query(DubbingSpeaker).filter_by(speaker_uuid=uid_a).one()
        assert sp_a_after.display_name == "Thầy Minh"
        assert seg0.voice_override_id == "Trúc Ly"


def test_legacy_character_correction_migration_never_blindly_maps(isolated_db: Path, tmp_path: Path):
    leg = tmp_path / "legacy_corrections.json"
    leg.write_text(
        json.dumps({"operations": [{"type": "rename", "character_id": "CHAR_002", "display_name": "Trần Xuyên"}]}),
        encoding="utf-8",
    )
    with session_scope() as db:
        proj_id, _tid, _subs = _seed_project(db)
        rep = migrate_legacy_character_corrections(db, proj_id, leg)
        assert rep["found"] is True
        assert rep["migrated_safe"] == 0
        assert rep["needs_review"] == 1
        assert rep["items"][0]["status"] == "needs_manual_review"


def test_speaker_models_ready():
    info = check_speaker_models()
    assert info["dependencies_ok"] is True
    assert info["models_dir"].endswith("speaker_models")


def test_missing_model_detection_and_download_checksum_guard(isolated_db: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.services.speaker_engine import (
        SEG_MODEL_NAME,
        SPEAKER_MODEL_SPECS,
        download_speaker_models,
        run_audio_diarization,
    )

    # 1. Missing model state inside isolated tmp storage
    info = check_speaker_models()
    assert info["ready"] is False
    assert SEG_MODEL_NAME in info["missing_models"]

    # 2. run_audio_diarization fails cleanly instead of crashing or fabricating speakers
    with pytest.raises(RuntimeError, match="Thiếu model"):
        run_audio_diarization(source_audio_path=isolated_db / "fake.wav")

    # 3. API returns HTTP 400 cleanly when models are missing
    with session_scope() as db:
        proj_id, _tid, _subs = _seed_project(db)
    client = TestClient(create_app())
    r_status = client.get("/api/speakers/models/status")
    assert r_status.status_code == 200 and r_status.json()["ready"] is False
    r_an = client.post(f"/api/projects/{proj_id}/speakers/analyze", json={})
    assert r_an.status_code == 400 and "chưa sẵn sàng" in r_an.json()["detail"].lower()

    # 4. download_speaker_models rejects corrupted checksum and cleans up .part file
    import urllib.request
    import io

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: _FakeResp(b"corrupted-bytes"))
    with pytest.raises(RuntimeError, match="SHA-256"):
        download_speaker_models(force=True)
    mdir = Path(info["models_dir"])
    assert not any(mdir.glob("*.part"))
    assert not (mdir / SEG_MODEL_NAME).exists()
    assert SEG_MODEL_NAME in SPEAKER_MODEL_SPECS


def test_dubbing_quality_upgrades_credits_clean_text_emotion_slack_and_f0():
    from app.services.prosody_service import (
        clean_text_for_tts,
        get_emotion_db_offset,
        is_credit_or_metadata_line,
    )
    from app.services.speaker_engine import (
        _consolidate_over_split_clusters,
        estimate_f0_hz,
        map_turns_to_subtitles,
    )
    from app.services.voice_recommender import _estimate_frame_f0_autocorr

    # 1. Credit detector skips end-credit OCR lines across VI/ZH/EN without touching normal dialogue
    from app.pipeline.text_filters import is_credit_or_metadata_line as is_credit_shared
    from app.pipeline.validator import validate_segments
    from types import SimpleNamespace

    assert is_credit_or_metadata_line("Nhà sản xuất: Hạ Thiên Muội Muội\nĐạo diễn, biên kịch, hậu kỳ: Trương Vấn Sơ")
    assert is_credit_or_metadata_line("Mã Ái Giác vai Bà Chanh\nVương Huyễn Lâm vai Thầy tuyển sinh")
    assert is_credit_or_metadata_line("Hộ Phổ Tự Thành, Hộ Cao Na Lỗ, Hộ Phổ Đức Phúc,")
    assert is_credit_shared("制片人:夏天妹妹\n导演编剧后期:张问初\n夏果文化2026年10月作品")
    assert is_credit_shared("马爱觉饰柠檬奶奶\n王炫霖饰邰城建筑学院招生老师")
    assert is_credit_shared("普字成户、高那鲁户、普德福户、")
    assert is_credit_shared("Directed by John Doe")
    assert not is_credit_or_metadata_line("Tôi tên Trần Xuyên, bên tổ tuyển sinh Đại học Thanh Hoa.")
    assert not is_credit_or_metadata_line("Hôm nay bạn có khỏe không?")
    assert not is_credit_shared("我叫陈川，是清华云南招生办的实习老师")

    # Validator suppresses missing-translation / CPS / line-count warnings on credits
    credit_seg = SimpleNamespace(
        id="c1", segment_index=1, start_seconds=609.0, end_seconds=614.0,
        original_text="制片人:夏天妹妹\n导演编剧后期:张问初", translated_text="", review_status="skipped_credit",
    )
    normal_seg = SimpleNamespace(
        id="n1", segment_index=2, start_seconds=1.0, end_seconds=2.5,
        original_text="你好", translated_text="", review_status="pending",
    )
    v_issues = validate_segments([normal_seg, credit_seg])
    assert v_issues["c1"] == []
    assert any("Chưa có bản dịch" in x for x in v_issues["n1"])

    # 2. TTS text cleanup removes editorial notes & cleans line breaks
    assert clean_text_for_tts("Quên mất (nói sao rồi)...") == "Quên mất..."
    assert clean_text_for_tts("Khỏe.\nCảm ơn bạn.") == "Khỏe. Cảm ơn bạn."
    assert clean_text_for_tts("Cùng hát nào\nHãy hát nhé!") == "Cùng hát nào. Hãy hát nhé!"
    assert clean_text_for_tts("[cười] Haha hay quá!") == "[cười] Haha hay quá!"

    # 3. Emotion dB offsets preserve clear contrast (whisper < sad < calm < neutral < cheerful < angry)
    assert get_emotion_db_offset({"emotion": "whisper"}) < get_emotion_db_offset({"emotion": "sad"})
    assert get_emotion_db_offset({"emotion": "sad"}) < get_emotion_db_offset({"emotion": "neutral"})
    assert get_emotion_db_offset({"emotion": "neutral"}) < get_emotion_db_offset({"emotion": "cheerful"})
    assert get_emotion_db_offset({"emotion": "cheerful"}) < get_emotion_db_offset({"emotion": "angry"})

    # 4. Octave-safe F0 locks onto true 125 Hz fundamental even when 250 Hz 2nd harmonic is stronger
    sr = 16000
    t = np.arange(3200, dtype=np.float32) / sr
    sig = 0.45 * np.sin(2 * np.pi * 125 * t) + 0.52 * np.sin(2 * np.pi * 250 * t)
    f0_vr = _estimate_frame_f0_autocorr(sig[:512], sr)
    f0_se = estimate_f0_hz(sig, sr)
    assert f0_vr is not None and 115.0 <= f0_vr <= 135.0
    assert f0_se is not None and 115.0 <= f0_se <= 135.0

    # 5. Consolidation refuses to merge distinct F0 speakers (ratio > 1.42)
    rng = np.random.default_rng(7)
    base_emb = rng.standard_normal(192).astype(np.float32)
    base_emb /= np.linalg.norm(base_emb)
    turns = []
    for i in range(4):
        turns.append({"speaker_label": "SPEAKER_00", "duration_seconds": 2.0, "f0_hz": 120.0, "rms_energy": 0.05, "embedding": base_emb, "is_anchor": True})
        turns.append({"speaker_label": "SPEAKER_01", "duration_seconds": 2.0, "f0_hz": 240.0, "rms_energy": 0.05, "embedding": base_emb, "is_anchor": True})
    stats = _consolidate_over_split_clusters(turns)
    assert stats["merges"] == 0 and stats["final_clusters"] == 2

    # 6. Center-window tie-breaker resolves boundary-spanning cues cleanly
    bt = [
        {"id": "t1", "speaker_uuid": "u1", "speaker_id": "SPEAKER_01", "start_time": 0.0, "end_time": 1.4, "confidence": 0.9, "is_overlap": False},
        {"id": "t2", "speaker_uuid": "u2", "speaker_id": "SPEAKER_02", "start_time": 1.4, "end_time": 3.0, "confidence": 0.9, "is_overlap": False},
    ]
    cues = [{"id": "c1", "start_seconds": 1.0, "end_seconds": 2.5}]
    # Center 60% of [1.0, 2.5] is [1.3, 2.2] -> u2 covers 0.8s (89%) vs u1 0.1s (11%)
    mapped = map_turns_to_subtitles(bt, cues)
    assert mapped[0]["speaker_uuid"] == "u2"


def test_dual_model_auditor_and_fallback_behavior(isolated_db: Path, monkeypatch: pytest.MonkeyPatch):
    """Cover conservative dual-model split, anti-oversplit, reassign-before-new, and missing/corrupt fallback."""
    from app.services.speaker_engine import (
        EMB2_MODEL_NAME,
        _audit_and_recluster_dual_model,
        check_speaker_models,
    )

    rng = np.random.default_rng(42)

    def _unit(v: np.ndarray) -> np.ndarray:
        return (v / np.linalg.norm(v)).astype(np.float32)

    # 1. Missing optional WeSpeaker model keeps core check_speaker_models ready=True and secondary_emb_ready=False
    info = check_speaker_models()
    assert info["secondary_emb_ready"] is False
    assert EMB2_MODEL_NAME in info["missing_optional_models"]

    # 2. Orthogonal foreign outlier (#008-like) inside cohesive majority (#009/#011/#013-like) MUST split cleanly
    base_g1 = _unit(rng.standard_normal(192))
    base_t1 = _unit(rng.standard_normal(192))
    base_g2 = _unit(rng.standard_normal(256))
    base_t2 = _unit(rng.standard_normal(256))

    turns_split = []
    for i in range(4):
        turns_split.append({
            "speaker_label": "SPEAKER_06",
            "duration_seconds": 2.5,
            "is_overlap": False,
            "embedding": _unit(base_g1 + 0.045 * rng.standard_normal(192)),
            "embedding_m2": _unit(base_g2 + 0.04 * rng.standard_normal(256)),
        })
    turns_split.append({
        "speaker_label": "SPEAKER_06",
        "duration_seconds": 1.9,
        "is_overlap": False,
        "embedding": base_t1,
        "embedding_m2": base_t2,
    })
    res_split = _audit_and_recluster_dual_model(turns_split)
    assert res_split["auditor_splits"] == 1
    assert len({t["speaker_label"] for t in turns_split[:4]}) == 1
    assert turns_split[4]["speaker_label"] != turns_split[0]["speaker_label"]

    # 3. Disagreement between M1 and M2 (e.g. shouting/noise only affects M1) MUST NOT split
    turns_disagree = []
    for i in range(4):
        turns_disagree.append({
            "speaker_label": "SPEAKER_01",
            "duration_seconds": 2.2,
            "is_overlap": False,
            "embedding": _unit(base_g1 + 0.045 * rng.standard_normal(192)),
            "embedding_m2": _unit(base_g2 + 0.04 * rng.standard_normal(256)),
        })
    turns_disagree.append({
        "speaker_label": "SPEAKER_01",
        "duration_seconds": 2.0,
        "is_overlap": False,
        "embedding": base_t1,  # foreign in M1
        "embedding_m2": _unit(base_g2 + 0.04 * rng.standard_normal(256)),  # SAME speaker in M2!
    })
    res_keep = _audit_and_recluster_dual_model(turns_disagree)
    assert res_keep["auditor_splits"] == 0
    assert len({t["speaker_label"] for t in turns_disagree}) == 1
    assert any(t.get("auditor_flagged") for t in turns_disagree)

    # 4. Isolated foreign turn matching an EXISTING cluster MUST reassign instead of creating a new speaker ID
    base_o1 = _unit(rng.standard_normal(192))
    base_o2 = _unit(rng.standard_normal(256))
    turns_reassign = [
        {"speaker_label": "SPEAKER_00", "duration_seconds": 2.5, "is_overlap": False, "embedding": _unit(base_g1 + 0.03 * rng.standard_normal(192)), "embedding_m2": _unit(base_g2 + 0.03 * rng.standard_normal(256))},
        {"speaker_label": "SPEAKER_00", "duration_seconds": 2.5, "is_overlap": False, "embedding": _unit(base_g1 + 0.03 * rng.standard_normal(192)), "embedding_m2": _unit(base_g2 + 0.03 * rng.standard_normal(256))},
        {"speaker_label": "SPEAKER_00", "duration_seconds": 2.5, "is_overlap": False, "embedding": _unit(base_g1 + 0.03 * rng.standard_normal(192)), "embedding_m2": _unit(base_g2 + 0.03 * rng.standard_normal(256))},
        {"speaker_label": "SPEAKER_00", "duration_seconds": 2.0, "is_overlap": False, "embedding": _unit(base_o1 + 0.02 * rng.standard_normal(192)), "embedding_m2": _unit(base_o2 + 0.02 * rng.standard_normal(256))},
        {"speaker_label": "SPEAKER_01", "duration_seconds": 2.5, "is_overlap": False, "embedding": _unit(base_o1 + 0.03 * rng.standard_normal(192)), "embedding_m2": _unit(base_o2 + 0.03 * rng.standard_normal(256))},
        {"speaker_label": "SPEAKER_01", "duration_seconds": 2.5, "is_overlap": False, "embedding": _unit(base_o1 + 0.03 * rng.standard_normal(192)), "embedding_m2": _unit(base_o2 + 0.03 * rng.standard_normal(256))},
    ]
    res_re = _audit_and_recluster_dual_model(turns_reassign)
    assert res_re["auditor_splits"] == 0
    assert res_re["auditor_reassigned"] == 1
    assert turns_reassign[3]["speaker_label"] == "SPEAKER_01"

    # 5. Clean cohesive cluster stays untouched (zero false splits)
    turns_clean = [
        {
            "speaker_label": "SPEAKER_02",
            "duration_seconds": 2.0,
            "is_overlap": False,
            "embedding": _unit(base_g1 + 0.04 * rng.standard_normal(192)),
            "embedding_m2": _unit(base_g2 + 0.035 * rng.standard_normal(256)),
        }
        for _ in range(5)
    ]
    res_clean = _audit_and_recluster_dual_model(turns_clean)
    assert res_clean["auditor_splits"] == 0 and res_clean["auditor_kept_uncertain"] == 0
    assert len({t["speaker_label"] for t in turns_clean}) == 1

    # 6. Dual-model Reassignment-Before-Split (Path B, #008-like: M1 centroid borderline ~0.43,
    #    both models agree 100%, LOO stable, and target Teacher cluster beats Grandma by >= +0.15!)
    #    Construct #008 with exact 0.42 similarity to Grandma in M1 and 0.35 in M2,
    #    and ~0.62 similarity to Teacher cluster in BOTH M1 and M2!
    def _mix_unit(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
        return _unit(alpha * a + (1.0 - alpha) * b)

    # Orthogonal basis vectors for clean deterministic similarities
    g1, t1 = base_g1, _unit(base_t1 - float(np.dot(base_t1, base_g1)) * base_g1)
    g2, t2 = base_g2, _unit(base_t2 - float(np.dot(base_t2, base_g2)) * base_g2)
    # Outlier with cos(outlier, g1) ≈ 0.42 in M1, cos(outlier, g2) ≈ 0.35 in M2
    out1 = _unit(0.42 * g1 + float(np.sqrt(1 - 0.42**2)) * t1)
    out2 = _unit(0.35 * g2 + float(np.sqrt(1 - 0.35**2)) * t2)
    # Match realistic Grandma intra-cluster dispersion (p10~0.32, med~0.44)
    turns_pathb = [
        {"speaker_label": "SPEAKER_05", "duration_seconds": 2.2, "is_overlap": False, "embedding": _unit(0.70 * g1 + 0.714 * _unit(rng.standard_normal(192))), "embedding_m2": _unit(0.70 * g2 + 0.714 * _unit(rng.standard_normal(256)))}
        for _ in range(4)
    ] + [
        {"speaker_label": "SPEAKER_05", "duration_seconds": 1.89, "is_overlap": False, "embedding": out1, "embedding_m2": out2},
        {"speaker_label": "SPEAKER_04", "duration_seconds": 2.5, "is_overlap": False, "embedding": _unit(0.65 * t1 + 0.1 * g1), "embedding_m2": _unit(0.65 * t2 + 0.1 * g2)},
        {"speaker_label": "SPEAKER_04", "duration_seconds": 2.5, "is_overlap": False, "embedding": _unit(0.65 * t1 + 0.1 * g1), "embedding_m2": _unit(0.65 * t2 + 0.1 * g2)},
    ]
    res_pb = _audit_and_recluster_dual_model(turns_pathb)
    assert res_pb["auditor_splits"] == 0  # NO new singleton cluster!
    assert res_pb["auditor_reassigned"] == 1
    assert turns_pathb[4]["speaker_label"] == "SPEAKER_04"
