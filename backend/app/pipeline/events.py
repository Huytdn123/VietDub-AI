from __future__ import annotations

import asyncio
import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List


class JobEventBus:
    """Thread-safe pub/sub event bus bridging sync background workers to async SSE streams."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: Dict[str, List[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = defaultdict(list)
        self._latest: Dict[str, Dict[str, Any]] = {}

    def publish(self, job_id: str, event_type: str, payload: Dict[str, Any]) -> None:
        envelope = {
            "event": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        with self._lock:
            self._latest[job_id] = envelope
            subs = list(self._subscribers.get(job_id, []))

        for loop, queue in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, envelope)

    def get_latest(self, job_id: str) -> Dict[str, Any] | None:
        with self._lock:
            return self._latest.get(job_id)

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers[job_id].append((loop, queue))
            latest = self._latest.get(job_id)
        if latest is not None:
            queue.put_nowait(latest)
        return queue

    def unsubscribe(self, job_id: str, queue: asyncio.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [(lp, q) for (lp, q) in subs if q is not queue]


job_event_bus = JobEventBus()


def format_sse_data(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)
