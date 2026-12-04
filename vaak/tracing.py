"""Bounded, transcript-free turn traces and metrics."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from datetime import UTC, datetime
from uuid import uuid4

from loguru import logger


class TraceStore:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.events: deque[dict] = deque(maxlen=10000)
        self.counts: Counter = Counter()

    def record(
        self, trace_id: str, session_id: str, language: str, event: str, **measurements
    ) -> None:
        row = {
            "trace_id": trace_id,
            "session_id": session_id,
            "language": language,
            "event": event,
            "monotonic_ns": time.perf_counter_ns(),
            "utc": datetime.now(UTC).isoformat(),
        }
        row.update(measurements)
        with self.lock:
            self.events.append(row)
            self.counts[event] += 1
        logger.info("voice_event {}", json.dumps(row))

    def snapshot(self) -> list[dict]:
        with self.lock:
            return list(self.events)

    def metrics(self) -> str:
        with self.lock:
            return "".join(
                f'vaak_events_total{{event="{event}"}} {count}\n'
                for event, count in sorted(self.counts.items())
            )


STORE = TraceStore()


class TurnTrace:
    def __init__(self, session_id: str, language: str) -> None:
        self.id = str(uuid4())
        self.session_id = session_id
        self.language = language
        self.seen: set[str] = set()
        self.lock = threading.Lock()

    def mark(self, event: str, **measurements) -> None:
        with self.lock:
            if event in self.seen:
                return
            self.seen.add(event)
            STORE.record(self.id, self.session_id, self.language, event, **measurements)


class AudioTraceMiddleware:
    """Timestamp the first WebSocket audio payload at the ASGI send boundary."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "websocket":
            return await self.app(scope, receive, send)
        trace_info = None

        async def traced_send(message):
            nonlocal trace_info
            if message["type"] == "websocket.send" and message.get("text"):
                try:
                    payload = json.loads(message["text"])
                except ValueError:
                    payload = {}
                if payload.get("type") == "vaak_trace":
                    trace_info = payload
                if (
                    payload.get("event") == "media"
                    and payload.get("media", {}).get("payload")
                    and trace_info
                ):
                    STORE.record(
                        trace_info["trace_id"],
                        trace_info["session_id"],
                        trace_info["language"],
                        "first_audio_byte_out",
                    )
                    trace_info = None
            await send(message)

        await self.app(scope, receive, traced_send)
