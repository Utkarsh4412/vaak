"""Integration tests for barge-in and turn interruption."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Generator
from unittest.mock import MagicMock

import numpy as np

from vaak.agent import SessionReplyOnPause, VoiceHandler
from vaak.barge_in import BargeInController
from vaak.config import AgentConfig
from vaak.interfaces import BaseLLM, BaseSTT, BaseTTS
from vaak.pipeline import Pipeline
from vaak.session import Session
from vaak.tracing import TurnTrace


def test_transport_cleanup_does_not_wait_on_its_own_event_loop():
    async def exercise():
        template = VoiceHandler(
            AgentConfig(), _stt=DummySTT(), _llm=SlowStreamingLLM(["Hello."]), _tts=SlowTTS()
        )
        handler = template.copy()
        handler.session.trace = TurnTrace(handler.session.id, "en")
        trace_id = handler.session.trace.id
        pause = SessionReplyOnPause(handler, model=MagicMock())
        pause._loop = asyncio.get_running_loop()
        channel = MagicMock(readyState="open")
        pause.set_channel(channel)
        pause.send_message_sync = MagicMock(side_effect=AssertionError("Blocking own event loop"))
        pause.reset()
        message = json.loads(channel.send.call_args.args[0])
        assert message == {"type": "vaak_turn_end", "trace_id": trace_id}
        assert handler.session.trace is None
        channel.readyState = "closed"
        handler.session.trace = TurnTrace(handler.session.id, "en")
        pause.reset()
        assert channel.send.call_count == 1

    asyncio.run(exercise())


def test_speech_onset_clears_old_audio_and_preserves_interrupt_input():
    template = VoiceHandler(
        AgentConfig(), _stt=DummySTT(), _llm=SlowStreamingLLM(["Hello."]), _tts=SlowTTS()
    )
    handler = template.copy()
    handler.session.is_speaking = True
    handler.session.trace = TurnTrace(handler.session.id, "en")
    vad = MagicMock()
    vad.vad.return_value = (0.3, [{"start": 0, "end": 5000}])
    pause = SessionReplyOnPause(handler, model=vad)
    pause.state.responding = True
    pending_trace = TurnTrace(handler.session.id, "en")
    pause._pending_trace = pending_trace
    pause._clear_queue = MagicMock()
    pause.send_message_sync = MagicMock()
    assert not pause.determine_pause(np.ones(9600, dtype=np.int16), 16000, pause.state)
    assert handler.session.cancel.is_set()
    pause._clear_queue.assert_called_once()
    pause.reset()
    assert pause.state.stream.shape == (9600,)
    assert pause.state.started_talking
    assert not pause.state.responding
    assert handler.session.trace is pending_trace
    assert json.loads(pause.send_message_sync.call_args.args[0])["trace_id"] == pending_trace.id


class DummySTT(BaseSTT):
    def transcribe(self, audio: tuple[int, object], *, language: str | None = None) -> str:
        return "user speech"


class SlowStreamingLLM(BaseLLM):
    def __init__(self, sentences: list[str], delay_s: float = 0.05) -> None:
        self.sentences = sentences
        self.delay_s = delay_s

    def generate(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        return " ".join(self.sentences)

    def generate_stream(
        self, messages: list[dict[str, str]], **kwargs: object
    ) -> Generator[str, None, None]:
        for sentence in self.sentences:
            time.sleep(self.delay_s)
            yield sentence + " "


class SlowTTS(BaseTTS):
    def __init__(self, chunk_delay_s: float = 0.02) -> None:
        self.chunk_delay_s = chunk_delay_s
        self.synthesized_chunks: int = 0

    def synthesize(
        self, text: str, *, language: str = "en"
    ) -> Generator[tuple[int, np.ndarray], None, None]:
        for _ in range(3):
            time.sleep(self.chunk_delay_s)
            self.synthesized_chunks += 1
            yield (24000, np.zeros(240, dtype=np.float32))


def test_barge_in_controller_lifecycle() -> None:
    controller = BargeInController()
    assert not controller.is_cancelled

    controller.request_cancel()
    assert controller.is_cancelled
    assert controller.event.is_set()

    controller.reset()
    assert not controller.is_cancelled
    assert not controller.event.is_set()

    # Test attaching to existing session
    session = Session()
    controller.attach_session(session)
    assert not controller.is_cancelled
    session.request_cancel()
    assert controller.is_cancelled


def test_voice_handler_handle_barge_in() -> None:
    cfg = AgentConfig()
    template = VoiceHandler(
        cfg, _stt=DummySTT(), _llm=SlowStreamingLLM(["Hello."]), _tts=SlowTTS()
    )
    handler = template.copy()

    assert handler.session is not None
    assert handler.barge_in is not None

    # When not speaking, barge-in is ignored (echo false-positive guard)
    assert handler.session.is_speaking is False
    assert handler.handle_barge_in() is False
    assert not handler.barge_in.is_cancelled

    # When speaking, barge-in is triggered
    handler.session.is_speaking = True
    assert handler.handle_barge_in() is True
    assert handler.barge_in.is_cancelled
    assert handler.session.cancel.is_set()


def test_barge_in_stops_streaming_pipeline_within_window() -> None:
    llm = SlowStreamingLLM(
        ["First sentence.", "Second sentence.", "Third sentence."], delay_s=0.03
    )
    tts = SlowTTS(chunk_delay_s=0.03)
    pipeline = Pipeline(
        stt=DummySTT(),
        llm=llm,
        tts=tts,
        system_prompt="sys",
        streaming=True,
    )
    session = Session()
    barge = BargeInController(session.cancel)
    audio = (16000, np.zeros(1600, dtype=np.float32))

    chunks_received: list[tuple[int, np.ndarray]] = []

    def consume() -> None:
        for chunk in pipeline.run(session, audio):
            chunks_received.append(chunk)

    t = threading.Thread(target=consume)
    t.start()

    # Wait until session begins speaking (first audio reached output)
    deadline = time.time() + 2.0
    while not session.is_speaking and time.time() < deadline:
        time.sleep(0.01)

    assert session.is_speaking

    # Simulate user barge-in mid-reply
    barge.request_cancel()
    t.join(timeout=2.0)

    # Pipeline stopped promptly without finishing all 3 sentences (3 sentences * 3 chunks = 9 chunks)
    assert len(chunks_received) < 9
    # History must NOT be committed on cancelled turn
    assert len(session.history) == 0


def test_build_stream_options(monkeypatch) -> None:
    monkeypatch.setattr("vaak.agent.LocalVad", MagicMock())
    cfg = AgentConfig(vad_threshold=0.6, min_silence_ms=600)
    handler = VoiceHandler(cfg, _stt=DummySTT(), _llm=SlowStreamingLLM(["hi"]), _tts=SlowTTS())
    stream = handler.build_stream()
    assert stream is not None
    first = stream.event_handler.copy()
    second = stream.event_handler.copy()
    assert first.fn.session is not None
    assert first.fn.session is not second.fn.session
    assert first.fn.session.history is not second.fn.session.history
    assert stream.concurrency_limit == cfg.max_concurrent_sessions


def test_endpoint_preserves_prefix_and_waits_for_trailing_silence():
    cfg = AgentConfig(min_silence_ms=500)
    handler = VoiceHandler(
        cfg, _stt=DummySTT(), _llm=SlowStreamingLLM(["hi"]), _tts=SlowTTS()
    ).copy()
    model = MagicMock()
    model.vad.side_effect = [
        (0, []),
        (0.6, [{"start": 9600, "end": 19200}]),
        (0.6, [{"start": 9600, "end": 19200}]),
    ]
    pause = SessionReplyOnPause(handler, model=model)
    assert not pause.determine_pause(np.zeros(9600, dtype=np.int16), 16000, pause.state)
    assert not pause.determine_pause(np.ones(9600, dtype=np.int16), 16000, pause.state)
    assert pause.determine_pause(np.zeros(9600, dtype=np.int16), 16000, pause.state)
    assert pause.state.stream.shape == (28800,)
    assert np.array_equal(pause.state.stream[9600:19200], np.ones(9600))


def test_max_concurrent_sessions_busy_response() -> None:
    """Verify that exceeding max_concurrent_sessions returns busy PCM response within 200ms."""
    cfg = AgentConfig(max_concurrent_sessions=1)
    template = VoiceHandler(
        cfg,
        _stt=DummySTT(),
        _llm=SlowStreamingLLM(["Active session conversation."]),
        _tts=SlowTTS(chunk_delay_s=0.08),
    )

    handler_1 = template.copy()
    handler_2 = template.copy()
    dummy_audio = (16000, np.zeros(1600, dtype=np.float32))

    started = threading.Event()

    def run_first() -> None:
        started.set()
        list(handler_1(dummy_audio))

    t = threading.Thread(target=run_first)
    t.start()
    started.wait()
    time.sleep(0.02)  # ensure handler_1 is inside pipeline.run holding semaphore

    # Handler 2 attempts to run while Handler 1 is executing
    t0 = time.perf_counter()
    chunks_2 = list(handler_2(dummy_audio))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Must return immediately (< 200 ms) with busy tone
    assert latency_ms < 200.0
    assert len(chunks_2) == 1
    sr, pcm = chunks_2[0]
    assert sr == 24000
    assert isinstance(pcm, np.ndarray)

    t.join(timeout=3.0)
