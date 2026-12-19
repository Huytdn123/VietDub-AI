"""Windows-friendly Uvicorn runner for VietDub AI with graceful shutdown handling.

Supports:
1. Ctrl+C / Ctrl+Break in the console.
2. Clicking the X button on the Backend console window (via Win32 SetConsoleCtrlHandler).
3. Loopback shutdown requests from start.ps1 via POST /api/health/shutdown with X-Shutdown-Token.
"""
from __future__ import annotations

import argparse
import ctypes
import logging
import os
import sys
import threading
import time

import uvicorn

from app.main import app
from app.routers.health import register_shutdown_callback

logger = logging.getLogger("vietdub.runner")

# Win32 console control event constants
_CTRL_C_EVENT = 0
_CTRL_BREAK_EVENT = 1
_CTRL_CLOSE_EVENT = 2
_CTRL_LOGOFF_EVENT = 5
_CTRL_SHUTDOWN_EVENT = 6


def _install_windows_console_handler(
    trigger_shutdown,
    shutdown_done: threading.Event,
):
    """Install a Win32 ConsoleCtrlHandler so clicking X triggers graceful lifespan shutdown."""
    if os.name != "nt":
        return None

    handler_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_ulong)

    def _console_ctrl_handler(ctrl_type: int) -> bool:
        if ctrl_type in (_CTRL_C_EVENT, _CTRL_BREAK_EVENT):
            trigger_shutdown()
            return True
        if ctrl_type in (_CTRL_CLOSE_EVENT, _CTRL_LOGOFF_EVENT, _CTRL_SHUTDOWN_EVENT):
            logger.info("Received Windows console event %d; initiating graceful shutdown...", ctrl_type)
            trigger_shutdown()
            # Windows allows ~5s after CTRL_CLOSE_EVENT before terminating the process.
            finished = shutdown_done.wait(timeout=4.5)
            if not finished:
                logger.warning("Graceful shutdown did not finish within 4.5s window.")
            return True
        return False

    # Keep a strong reference so GC never collects the C callback.
    callback = handler_type(_console_ctrl_handler)
    ok = ctypes.windll.kernel32.SetConsoleCtrlHandler(callback, True)
    if not ok:
        logger.warning("Failed to install Windows SetConsoleCtrlHandler.")
        return None
    return callback


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VietDub AI FastAPI backend with graceful shutdown.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    shutdown_done = threading.Event()

    def _trigger_shutdown() -> None:
        if not server.should_exit:
            logger.info("Graceful shutdown requested; stopping Uvicorn server...")
            server.should_exit = True

    register_shutdown_callback(_trigger_shutdown)
    _win_cb = _install_windows_console_handler(_trigger_shutdown, shutdown_done)
    # Prevent linter warning about unused strong ref
    _ = _win_cb

    try:
        server.run()
    finally:
        register_shutdown_callback(None)
        shutdown_done.set()
        # Give any closing log flush a brief moment
        time.sleep(0.02)
    return 0


if __name__ == "__main__":
    sys.exit(main())
