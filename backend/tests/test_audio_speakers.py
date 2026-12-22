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
