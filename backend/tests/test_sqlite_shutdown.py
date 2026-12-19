"""Tests for SQLite WAL/SHM cleanup, worker shutdown ordering, and graceful backend shutdown."""
from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.database import close_database_cleanly, init_db, reset_database_engine, session_scope
from app.main import app
from app.models import Project
from app.pipeline.dubbing_worker import DubbingJobManager
from app.pipeline.export_worker import ExportJobManager
from app.pipeline.worker import JobManager, OcrPreviewManager
from app.routers.health import register_shutdown_callback


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _configure_temp_db(tmp_path: Path):
    storage = tmp_path / "storage"
    db_path = storage / "test_vietdub.db"
    os.environ["VIETDUB_STORAGE_DIR"] = str(storage)
    os.environ["VIETDUB_DATABASE_PATH"] = str(db_path)
    get_settings.cache_clear()
    reset_database_engine()
    return storage, db_path


@pytest.fixture()
def isolated_db(tmp_path: Path):
    old_storage = os.environ.get("VIETDUB_STORAGE_DIR")
    old_db = os.environ.get("VIETDUB_DATABASE_PATH")
    storage, db_path = _configure_temp_db(tmp_path)
    try:
        init_db()
        yield storage, db_path
    finally:
        reset_database_engine()
        if old_storage is None:
            os.environ.pop("VIETDUB_STORAGE_DIR", None)
        else:
            os.environ["VIETDUB_STORAGE_DIR"] = old_storage
        if old_db is None:
            os.environ.pop("VIETDUB_DATABASE_PATH", None)
        else:
            os.environ["VIETDUB_DATABASE_PATH"] = old_db
        get_settings.cache_clear()


def test_close_database_cleanly_checkpoints_and_removes_wal_shm(isolated_db: tuple[Path, Path]):
    _storage, db_path = isolated_db
    wal_path = Path(f"{db_path}-wal")
    shm_path = Path(f"{db_path}-shm")

    with session_scope() as db:
        p = Project(name="Shutdown Checkpoint Test")
        db.add(p)
        db.flush()
        pid = p.id

    # While pooled connection is open in WAL mode, WAL/SHM files exist.
    assert wal_path.exists() or shm_path.exists()

    result = close_database_cleanly(max_retries=3, retry_delay_sec=0.1)
    assert result["ok"] is True
    assert result["busy"] == 0
    assert result["checkpointed"] >= result["log"]
    assert result["error"] is None

    # After all connections close, SQLite itself removes -wal and -shm.
    assert not wal_path.exists(), f"WAL file should be removed by SQLite after clean close: {wal_path}"
    assert not shm_path.exists(), f"SHM file should be removed by SQLite after clean close: {shm_path}"

    # Reopen and verify data survived intact.
    init_db()
    with session_scope() as db:
        loaded = db.get(Project, pid)
        assert loaded is not None
        assert loaded.name == "Shutdown Checkpoint Test"


def test_close_database_cleanly_reports_busy_without_losing_data(isolated_db: tuple[Path, Path]):
    _storage, db_path = isolated_db

    with session_scope() as db:
        p = Project(name="Busy Lock Test")
        db.add(p)
        db.flush()
        pid = p.id

    # Hold an external read transaction open to force sqlite busy != 0 during TRUNCATE checkpoint.
    blocker = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        blocker.execute("BEGIN")
        blocker.execute("SELECT count(*) FROM projects").fetchone()

        result = close_database_cleanly(max_retries=2, retry_delay_sec=0.05)
        assert result["ok"] is False
        assert result["busy"] != 0
        assert result["error"] is not None
    finally:
        blocker.close()

    # Once blocker closes, retry succeeds cleanly and data is intact.
    ok_result = close_database_cleanly(max_retries=2, retry_delay_sec=0.05)
    assert ok_result["ok"] is True
    assert ok_result["busy"] == 0

    init_db()
    with session_scope() as db:
        loaded = db.get(Project, pid)
        assert loaded is not None
        assert loaded.name == "Busy Lock Test"


def test_job_managers_shutdown_waits_for_active_db_worker(isolated_db: tuple[Path, Path]):
    _storage, db_path = isolated_db
    jm = JobManager()
    ocr = OcrPreviewManager()
    em = ExportJobManager()
    dm = DubbingJobManager()

    worker_started = threading.Event()
    worker_finished = threading.Event()

    def _fake_db_job(job_id: str, *_args, **_kwargs):
        with jm._lock:
            jm._running_jobs.add(job_id)
        worker_started.set()
        try:
            # Wait briefly for shutdown cancel event, then write to DB before exiting.
            jm._get_cancel_event(job_id).wait(timeout=2.0)
            with session_scope() as db:
                db.add(Project(name="Written During Shutdown Drain"))
            worker_finished.set()
        finally:
            with jm._lock:
                jm._running_jobs.discard(job_id)

    jm._executor.submit(_fake_db_job, "job-drain-1")
    assert worker_started.wait(timeout=2.0)

    # Shutdown must wait for the worker to finish writing BEFORE close_database_cleanly.
    assert jm.shutdown(timeout_sec=3.0) is True
    assert worker_finished.is_set()
    assert ocr.shutdown(timeout_sec=2.0) is True
    assert em.shutdown(timeout_sec=2.0) is True
    assert dm.shutdown(timeout_sec=2.0) is True

    # New tasks submitted after shutdown are ignored cleanly.
    jm.start_or_resume_job("job-after-shutdown")
    assert "job-after-shutdown" not in jm._running_jobs

    res = close_database_cleanly()
    assert res["ok"] is True
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()

    init_db()
    with session_scope() as db:
        names = [p.name for p in db.query(Project).all()]
        assert "Written During Shutdown Drain" in names


def test_shutdown_endpoint_security_and_callback():
    called = threading.Event()
    register_shutdown_callback(called.set)
    try:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VIETDUB_SHUTDOWN_TOKEN", None)
            client = TestClient(app, client=("127.0.0.1", 50000))
            resp = client.post("/api/health/shutdown")
            assert resp.status_code == 403
            assert not called.is_set()

        with patch.dict(os.environ, {"VIETDUB_SHUTDOWN_TOKEN": "secret-test-token"}):
            client = TestClient(app, client=("127.0.0.1", 50000))
            bad = client.post("/api/health/shutdown", headers={"X-Shutdown-Token": "wrong"})
            assert bad.status_code == 403
            assert not called.is_set()

            ok = client.post("/api/health/shutdown", headers={"X-Shutdown-Token": "secret-test-token"})
            assert ok.status_code == 200
            assert ok.json()["ok"] is True
            assert called.is_set()
    finally:
        register_shutdown_callback(None)


def test_run_server_graceful_shutdown_cleans_wal_shm(tmp_path: Path):
    storage = tmp_path / "srv_storage"
    db_path = storage / "srv_vietdub.db"
    port = _find_free_port()
    token = "integration-shutdown-token-123"
    backend_dir = Path(__file__).resolve().parent.parent

    env = os.environ.copy()
    env["VIETDUB_STORAGE_DIR"] = str(storage)
    env["VIETDUB_DATABASE_PATH"] = str(db_path)
    env["VIETDUB_SHUTDOWN_TOKEN"] = token

    proc = subprocess.Popen(
        [sys.executable, "run_server.py", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(backend_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 20.0
        healthy = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate()
                pytest.fail(f"run_server.py exited prematurely ({proc.returncode}):\n{out}\n{err}")
            try:
                r = httpx.get(f"{base_url}/api/health", timeout=1.0)
                if r.status_code == 200:
                    healthy = True
                    break
            except Exception:
                time.sleep(0.2)
        assert healthy, "Backend did not become healthy in time"

        # Create a project so the DB has real writes in WAL mode.
        create_resp = httpx.post(
            f"{base_url}/api/projects",
            json={"name": "Graceful Exit Verification", "source_language": "en", "target_language": "vi"},
            timeout=5.0,
        )
        assert create_resp.status_code in (200, 201), create_resp.text
        proj_id = create_resp.json()["id"]

        # Trigger graceful shutdown (same mechanism start.ps1 uses on exit).
        shut_resp = httpx.post(
            f"{base_url}/api/health/shutdown",
            headers={"X-Shutdown-Token": token},
            timeout=5.0,
        )
        assert shut_resp.status_code == 200

        exit_code = proc.wait(timeout=15.0)
        assert exit_code == 0

        # SQLite should have cleanly checkpointed and removed -wal and -shm.
        assert db_path.is_file()
        assert not Path(f"{db_path}-wal").exists()
        assert not Path(f"{db_path}-shm").exists()

        # Verify persisted data using raw sqlite3 connection.
        conn = sqlite3.connect(str(db_path))
        try:
            row = conn.execute("SELECT name FROM projects WHERE id = ?", (proj_id,)).fetchone()
            assert row is not None
            assert row[0] == "Graceful Exit Verification"
        finally:
            conn.close()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
