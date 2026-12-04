"""Bounded, transcript-free turn traces and metrics."""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, OrderedDict, defaultdict, deque
from datetime import UTC, datetime
from uuid import uuid4

from loguru import logger


class TraceStore:
    STAGES = {
        "endpoint_to_stt": ("endpoint_decision", "stt_start"),
        "stt": ("stt_start", "stt_final"),
        "llm_first_token": ("llm_start", "llm_first_token"),
        "sentence_ready": ("llm_first_token", "tts_start"),
        "tts_first_chunk": ("tts_start", "first_tts_chunk"),
        "outbound_handoff": ("first_tts_chunk", "first_audio_byte_out"),
        "endpoint_to_first_audio": ("endpoint_decision", "first_audio_byte_out"),
    }
    BUCKETS = (0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)

    def __init__(self, *, max_events: int = 10000, max_trace_states: int = 1000) -> None:
        self.lock = threading.Lock()
        self.events: deque[dict] = deque(maxlen=max_events)
        self.counts: Counter = Counter()
        self.trace_states: OrderedDict[str, dict[str, int]] = OrderedDict()
        self.max_trace_states = max_trace_states
        self.duration_counts: Counter[str] = Counter()
        self.duration_sums: dict[str, float] = defaultdict(float)
        self.duration_buckets: Counter[tuple[str, float]] = Counter()

    def record(
        self, trace_id: str, session_id: str, language: str, event: str, **measurements
    ) -> None:
        row: dict = {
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
            state = self.trace_states.setdefault(trace_id, {})
            state.setdefault(event, row["monotonic_ns"])
            for stage, (start, end) in self.STAGES.items():
                observed_key = "observed:" + stage
                if start in state and end in state and observed_key not in state:
                    state[observed_key] = 1
                    duration = (state[end] - state[start]) / 1e9
                    if duration < 0:
                        self.counts["invalid_duration"] += 1
                        continue
                    self.duration_counts[stage] += 1
                    self.duration_sums[stage] += duration
                    for bound in self.BUCKETS:
                        if duration <= bound:
                            self.duration_buckets[stage, bound] += 1
            while len(self.trace_states) > self.max_trace_states:
                self.trace_states.popitem(last=False)
                self.counts["trace_state_evicted"] += 1
        logger.info("voice_event {}", json.dumps(row))

    def snapshot(self) -> list[dict]:
        with self.lock:
            return list(self.events)

    def metrics(self) -> str:
        with self.lock:
            counters = "".join(
                f'vaak_events_total{{event="{event}"}} {count}\n'
                for event, count in sorted(self.counts.items())
            )
            histograms = [
                "# HELP vaak_stage_duration_seconds Measured server stage intervals; endpoint timing excludes user endpoint delay.\n",
                "# TYPE vaak_stage_duration_seconds histogram\n",
            ]
            for stage, count in sorted(self.duration_counts.items()):
                for bound in self.BUCKETS:
                    histograms.append(
                        f'vaak_stage_duration_seconds_bucket{{stage="{stage}",le="{bound}"}} {self.duration_buckets[stage, bound]}\n'
                    )
                histograms.extend(
                    [
                        f'vaak_stage_duration_seconds_bucket{{stage="{stage}",le="+Inf"}} {count}\n',
                        f'vaak_stage_duration_seconds_sum{{stage="{stage}"}} {self.duration_sums[stage]}\n',
                        f'vaak_stage_duration_seconds_count{{stage="{stage}"}} {count}\n',
                    ]
                )
            return counters + "".join(histograms)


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

    def __init__(self, app, stream=None) -> None:
        self.app, self.stream = app, stream

    async def __call__(self, scope, receive, send):
        if scope["type"] != "websocket":
            return await self.app(scope, receive, send)

        async def traced_send(message):
            if message["type"] == "websocket.send" and message.get("text"):
                try:
                    payload = json.loads(message["text"])
                except ValueError:
                    payload = {}
                if (
                    payload.get("event") == "media"
                    and payload.get("media", {}).get("payload")
                    and self.stream is not None
                ):
                    for connections in tuple(self.stream.connections.values()):
                        for connection in connections:
                            if (
                                getattr(getattr(connection, "websocket", None), "scope", None)
                                is scope
                            ):
                                pause = getattr(connection, "stream_handler", None)
                                trace = pause.pop_output_trace() if pause is not None else None
                                if trace is not None:
                                    trace.mark("first_audio_byte_out")
                                    payload["trace_id"] = trace.id
                                    message = dict(message, text=json.dumps(payload))
                                break
            await send(message)

        await self.app(scope, receive, traced_send)
