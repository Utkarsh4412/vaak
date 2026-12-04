import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from vaak.agent import SessionReplyOnPause
from vaak.session import Session
from vaak.tracing import AudioTraceMiddleware, TraceStore, TurnTrace


def test_payload_keeps_its_output_trace_when_a_new_input_notice_arrives(monkeypatch):
    store = TraceStore()
    monkeypatch.setattr("vaak.tracing.STORE", store)
    old, new = TurnTrace("session", "en"), TurnTrace("session", "en")
    scope = {"type": "websocket"}
    pause = SimpleNamespace(pop_output_trace=MagicMock(side_effect=[old, old]))
    stream = SimpleNamespace(
        connections={
            "id": [SimpleNamespace(websocket=SimpleNamespace(scope=scope), stream_handler=pause)]
        }
    )
    sent = []

    async def app(scope, receive, send):
        await send(
            {
                "type": "websocket.send",
                "text": json.dumps({"type": "vaak_trace", "trace_id": new.id}),
            }
        )
        for _ in range(2):
            await send(
                {
                    "type": "websocket.send",
                    "text": json.dumps({"event": "media", "media": {"payload": "YQ=="}}),
                }
            )

    async def capture(message):
        sent.append(json.loads(message["text"]))

    asyncio.run(AudioTraceMiddleware(app, stream)(scope, None, capture))
    assert [message["trace_id"] for message in sent if message.get("event") == "media"] == [
        old.id,
        old.id,
    ]
    outputs = [event for event in store.snapshot() if event["event"] == "first_audio_byte_out"]
    assert len(outputs) == 1
    assert outputs[0]["trace_id"] == old.id


def test_output_trace_survives_reset_and_is_drained_with_the_audio_queue():
    handler = MagicMock()
    handler.session = Session()
    trace = TurnTrace(handler.session.id, "en")
    handler.session.trace = trace
    pause = SessionReplyOnPause(handler, model=MagicMock())
    pause._clear_queue = MagicMock()
    with patch("fastrtc.ReplyOnPause.emit", return_value=(24000, np.ones(10))):
        pause.emit()
        handler.session.trace = None
        assert pause.pop_output_trace() is trace
        pause.emit()
        pause.clear_queue()
        assert pause.pop_output_trace() is None
        pause._clear_queue.assert_called_once()
        handler.session.cancel.set()
        assert pause.emit() is None
        assert pause.pop_output_trace() is None
