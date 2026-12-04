"""
vaak/agent.py — FastRTC adapter creating a per-connection Session.

FastRTC's ReplyOnPause calls handler.copy() for each new WebRTC connection,
then calls the copy's __call__ method for each audio segment. This module
wraps the Pipeline in a handler class that:

  1. Stores all constructor config.
  2. Creates a fresh Session in copy() so each caller gets isolated history.
  3. Delegates process_audio() to Pipeline.run().
  4. Exposes a build_stream() helper that creates the FastRTC Stream.

The shared-memory bug in the original implementation (a single
history deque shared across all WebRTC callers) is fixed here:
copy() creates a new Session(uuid4()) for every connection.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Generator
from typing import cast

import numpy as np
import ollama
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastrtc import ReplyOnPause, Stream
from loguru import logger

from vaak.barge_in import BargeInController
from vaak.config import AgentConfig
from vaak.interfaces import BaseLLM, BaseSTT, BaseTTS
from vaak.llm.ollama import OllamaLLM
from vaak.pipeline import Pipeline
from vaak.session import Session
from vaak.stt.faster_whisper import FasterWhisperSTT
from vaak.stt.lang_detect import LangDetectRouter
from vaak.stt.moonshine import MoonshineSTT
from vaak.tracing import STORE, AudioTraceMiddleware, TurnTrace
from vaak.transport import StreamCleanupMiddleware
from vaak.tts.kokoro import KokoroTTS
from vaak.vad import LocalVad


class StartupError(RuntimeError):
    """An actionable local dependency error safe to display at startup."""


def check_ollama(config: AgentConfig) -> None:
    """Require the configured model before loading speech models."""
    url = f"{config.llm.ollama_host.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=2.0) as response:
            models = json.load(response).get("models", [])
    except Exception as exc:
        raise StartupError("Cannot reach Ollama. Start the local Ollama service.") from exc
    model = config.llm.model
    expected = model if ":" in model else f"{model}:latest"
    if expected not in {entry.get("name") for entry in models}:
        raise StartupError(
            f"Ollama model {model!r} is missing. Provision it before starting vaak."
        )


def prepare_ollama(config: AgentConfig) -> None:
    """Provision the selected model for the explicit one-command setup path."""
    try:
        check_ollama(config)
        return
    except StartupError:
        pass
    host = urllib.parse.urlparse(config.llm.ollama_host).hostname
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise StartupError("Automatic setup requires a loopback Ollama endpoint.")
    client = ollama.Client(host=config.llm.ollama_host, timeout=120)
    try:
        client.list()
    except Exception as exc:
        executable = shutil.which("ollama")
        if os.name != "nt" or executable is None:
            raise StartupError("Install and start the local Ollama service before setup.") from exc
        subprocess.Popen(
            [executable, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        time.sleep(3)
        try:
            client.list()
        except Exception as startup_exc:
            raise StartupError("The local Ollama service did not become ready.") from startup_exc
    try:
        check_ollama(config)
    except StartupError:
        client.pull(config.llm.model)
    check_ollama(config)


class SessionReplyOnPause(ReplyOnPause):
    """FastRTC clones the pause handler for each connection."""

    _pending_trace: TurnTrace | None = None
    _keep_pending_input: bool = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._outgoing_traces: deque[TurnTrace | None] = deque()
        self._outgoing_lock = threading.Lock()

    @property
    def clear_queue(self) -> Callable[[], None]:
        return self._clear_outgoing_queue

    def _clear_outgoing_queue(self) -> None:
        def clear():
            if self._clear_queue is not None:
                self._clear_queue()
            with self._outgoing_lock:
                self._outgoing_traces.clear()

        loop = getattr(self, "_loop", None)
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if loop is not None and loop.is_running() and current is not loop:
            loop.call_soon_threadsafe(clear)
        else:
            clear()

    def emit(self):
        session = cast("VoiceHandler", self.fn).session
        trace = session.trace if session is not None else None
        output = super().emit()
        if session is not None and session.cancel.is_set():
            return None
        if (
            isinstance(output, tuple)
            and len(output) >= 2
            and isinstance(output[1], np.ndarray)
            and output[1].size
        ):
            with self._outgoing_lock:
                self._outgoing_traces.append(trace)
        return output

    def pop_output_trace(self) -> TurnTrace | None:
        with self._outgoing_lock:
            return self._outgoing_traces.popleft() if self._outgoing_traces else None

    def _trace_notice(self, message: str) -> None:
        # Cleanup also invokes reset on the event loop. Waiting for that same
        # loop via send_message_sync deadlocks the entire server.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            self.send_message_sync(message)
        else:
            channel = self.channel
            if channel and getattr(channel, "readyState", "open") == "open":
                channel.send(message)

    def copy(self):
        return SessionReplyOnPause(
            cast("VoiceHandler", self.fn).copy(),
            self.startup_fn,
            self.algo_options,
            self.model_options,
            self.can_interrupt,
            self.expected_layout,
            self.output_sample_rate,
            self.output_frame_size,
            self.input_sample_rate,
            self.model,
        )

    def receive(self, frame):
        session = cast("VoiceHandler", self.fn).session
        if session is not None and self.state.responding and self._pending_trace is None:
            self._pending_trace = TurnTrace(session.id, session.language)
            self._pending_trace.mark("audio_in", received_during_previous_response=True)
        if session is not None and session.trace is None:
            session.trace = TurnTrace(session.id, session.language)
            session.trace.mark("audio_in")
            self._trace_notice(
                json.dumps(
                    {
                        "type": "vaak_trace",
                        "trace_id": session.trace.id,
                        "session_id": session.id,
                        "language": session.language,
                    }
                )
            )
        super().receive(frame)

    def determine_pause(self, audio, sampling_rate, state):
        # Keep context across VAD windows so quiet syllables are retained for STT.
        if len(audio) / sampling_rate < self.algo_options.audio_chunk_duration:
            return False
        state.buffer = None
        state.stream = audio if state.stream is None else np.concatenate((state.stream, audio))
        duration, chunks = self.model.vad((sampling_rate, state.stream), self.model_options)
        if not np.isfinite(duration):
            raise RuntimeError("VAD inference failed")
        if not chunks:
            # Bound idle input while preserving a pre-roll for speech onset.
            state.stream = state.stream[-2 * sampling_rate :]
            return False
        handler = cast("VoiceHandler", self.fn)
        if not state.started_talking:
            if duration < self.algo_options.started_talking_threshold:
                return False
            state.started_talking = True
            session = handler.session
            was_responding = state.responding
            if was_responding:
                self._keep_pending_input = True
                handler.handle_barge_in()
                if session is not None and session.trace:
                    session.trace.mark("barge_in_detected")
            onset_trace = (
                self._pending_trace if was_responding else session.trace if session else None
            )
            if onset_trace:
                onset_trace.mark("speech_start_decision")
            if self._clear_queue is not None:

                def clear_audio():
                    self.clear_queue()
                    if onset_trace:
                        onset_trace.mark("audio_queue_cleared")

                loop = getattr(self, "_loop", None)
                if loop is not None and loop.is_running():
                    loop.call_soon_threadsafe(clear_audio)
                else:
                    clear_audio()
        last_speech_end = chunks[-1]["end"] / 16000
        silence_seconds = len(state.stream) / sampling_rate - last_speech_end
        paused = silence_seconds >= handler._config.min_silence_ms / 1000
        trace = (
            self._pending_trace
            if self._keep_pending_input
            else handler.session.trace
            if handler.session
            else None
        )
        if paused and trace:
            trace.mark("endpoint_decision")
        return paused

    def reset(self):
        pending_state = (
            self.state if self._keep_pending_input and self.state.started_talking else None
        )
        pending_trace = self._pending_trace
        self._keep_pending_input = False
        self._pending_trace = None
        session = cast("VoiceHandler", self.fn).session
        if session is not None and session.trace:
            self._trace_notice(json.dumps({"type": "vaak_turn_end", "trace_id": session.trace.id}))
        super().reset()
        if pending_state is not None:
            self.state = pending_state
            self.state.responding = False
            self.state.responded_audio = False
            if self.state.pause_detected:
                self.event.set()
        if session is not None:
            session.trace = pending_trace if pending_state is not None else None
            if session.trace is not None:
                self._trace_notice(
                    json.dumps(
                        {
                            "type": "vaak_trace",
                            "trace_id": session.trace.id,
                            "session_id": session.id,
                            "language": session.language,
                        }
                    )
                )

    def shutdown(self):
        self._keep_pending_input = False
        self._pending_trace = None
        self.clear_queue()
        session = cast("VoiceHandler", self.fn).session
        if session is not None:
            session.request_cancel()
        self._close_generator()
        super().shutdown()


def make_busy_pcm(sample_rate: int = 24000, duration_s: float = 0.5) -> tuple[int, np.ndarray]:
    """Generate a short pulsed dual-frequency busy tone (480Hz + 620Hz) as PCM audio."""
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 480 * t) + 0.2 * np.sin(2 * np.pi * 620 * t)
    mask = (t % 0.25) < 0.12
    return sample_rate, (tone * mask).astype(np.float32)


class ActiveTurns:
    def __init__(self) -> None:
        self.count = 0
        self.lock = threading.Lock()


class VoiceHandler:
    """FastRTC-compatible audio handler.

    FastRTC calls handler.copy() per WebRTC connection and __call__ per segment.
    All heavy objects (STT model, LLM client, TTS model, Pipeline) are shared
    across copies. Session history and cancellation state are per-connection.

    Args:
        config: Validated AgentConfig.
        _session: Internal; set by copy(). Do not pass externally.
        _pipeline: Internal; set by copy(). Do not pass externally.
        _barge_in: Internal; set by copy(). Do not pass externally.
        _semaphore: Internal; concurrency limit semaphore shared across copies.
    """

    def __init__(
        self,
        config: AgentConfig,
        *,
        _stt: BaseSTT | None = None,
        _llm: BaseLLM | None = None,
        _tts: BaseTTS | None = None,
        _session: Session | None = None,
        _pipeline: Pipeline | None = None,
        _barge_in: BargeInController | None = None,
        _semaphore: threading.Semaphore | None = None,
        _turns: ActiveTurns | None = None,
    ) -> None:
        self._config = config

        # Shared (expensive) objects — created once, referenced by all copies.
        self._stt = _stt
        self._llm = _llm
        self._tts = _tts
        self._semaphore = (
            _semaphore
            if _semaphore is not None
            else threading.Semaphore(config.max_concurrent_sessions)
        )
        self._turns = _turns if _turns is not None else ActiveTurns()

        # Per-connection state — None on the "template" instance.
        self._session = _session
        self._pipeline = _pipeline
        self._barge_in = _barge_in

    @property
    def session(self) -> Session | None:
        """The active Session for this handler connection, if any."""
        return self._session

    @property
    def barge_in(self) -> BargeInController | None:
        """The active BargeInController for this handler connection, if any."""
        return self._barge_in

    @property
    def active_turns(self) -> int:
        """Number of active audio pipeline turns currently processing."""
        with self._turns.lock:
            return self._turns.count

    # ------------------------------------------------------------------
    # FastRTC protocol: copy() creates a per-connection instance
    # ------------------------------------------------------------------

    def copy(self) -> VoiceHandler:
        """Called by FastRTC once per new WebRTC connection.

        Creates a fresh Session (new uuid4) so each caller has isolated history.
        Heavy model objects are re-used from the template instance.
        """
        cfg = self._config
        session = Session(
            language=cfg.language,
            memory_turns=cfg.memory.memory_turns,
            summarize_threshold=cfg.memory.summarize_threshold,
            llm=self._llm,
        )
        barge_in = BargeInController(session.cancel)
        logger.info(f"New WebRTC connection — Session {session.id!r} lang={session.language!r}")
        assert self._stt is not None
        assert self._llm is not None
        assert self._tts is not None
        pipeline = Pipeline(
            stt=self._stt,
            llm=self._llm,
            tts=self._tts,
            system_prompt=cfg.system_prompt,
            max_tokens=cfg.llm.max_tokens,
            temperature=cfg.llm.temperature,
            top_p=cfg.llm.top_p,
            llm_error_reply=cfg.llm_error_reply,
            audit_log=cfg.audit_log,
        )
        return VoiceHandler(
            cfg,
            _stt=self._stt,
            _llm=self._llm,
            _tts=self._tts,
            _session=session,
            _pipeline=pipeline,
            _barge_in=barge_in,
            _semaphore=self._semaphore,
            _turns=self._turns,
        )

    # ------------------------------------------------------------------
    # FastRTC protocol: __call__ handles each audio segment
    # ------------------------------------------------------------------

    def handle_barge_in(self) -> bool:
        """Handle incoming speech during synthesis (barge-in).

        If the agent is currently speaking, requests pipeline cancellation and
        returns True. Returns False if agent was not speaking (not a barge-in).
        """
        if self._session is not None and self._session.is_speaking and self._barge_in is not None:
            logger.info(f"Barge-in triggered for session {self._session.id}")
            self._barge_in.request_cancel()
            return True
        return False

    def __call__(self, audio: tuple[int, object]) -> Generator[tuple[int, object], None, None]:
        """Process one audio segment — called by ReplyOnPause after VAD fires."""
        if self._session is None or self._pipeline is None:
            # Safety net: should never be called on the template instance.
            logger.error("VoiceHandler.__call__ on template (no session). Skipping.")
            return

        acquired = self._semaphore.acquire(blocking=False)
        if not acquired:
            logger.warning("Max concurrent sessions reached; yielding busy response.")
            yield make_busy_pcm()
            return
        with self._turns.lock:
            self._turns.count += 1
        try:
            yield from self._pipeline.run(self._session, audio)
        finally:
            with self._turns.lock:
                self._turns.count -= 1
            self._semaphore.release()

    # ------------------------------------------------------------------
    # FastRTC Stream builder
    # ------------------------------------------------------------------

    def build_stream(self) -> Stream:
        """Create and return the FastRTC Stream using ReplyOnPause."""
        model_options = None
        try:
            from fastrtc.pause_detection.silero import SileroVadOptions

            model_options = SileroVadOptions(
                threshold=self._config.vad_threshold,
                min_silence_duration_ms=self._config.min_silence_ms,
            )
        except Exception as exc:
            logger.warning(f"Could not initialize SileroVadOptions: {exc}")

        vad = LocalVad()
        self._vad_info = vad.model_info
        return Stream(
            SessionReplyOnPause(
                self,
                model_options=model_options,
                can_interrupt=True,
                model=vad,
            ),
            modality="audio",
            mode="send-receive",
            concurrency_limit=self._config.max_concurrent_sessions,
        )


# ---------------------------------------------------------------------------
# Factory: build a ready-to-serve VoiceHandler from an AgentConfig
# ---------------------------------------------------------------------------


def build_agent(config: AgentConfig) -> VoiceHandler:
    """Construct and warm up all components, return the FastRTC handler.

    Args:
        config: Validated AgentConfig.

    Returns:
        A VoiceHandler template; FastRTC will call .copy() per connection.
    """
    logger.info("Building vaak agent…")
    check_ollama(config)

    # STT
    stt: BaseSTT
    if config.stt.backend == "faster_whisper":
        stt = FasterWhisperSTT(
            model_size_or_path=config.stt.faster_whisper_model,
            compute_type=config.stt.faster_whisper_compute_type,
            default_language=config.language,
        )
    elif config.stt.backend == "router":
        stt = LangDetectRouter(
            MoonshineSTT(),
            FasterWhisperSTT(
                model_size_or_path=config.stt.faster_whisper_model,
                compute_type=config.stt.faster_whisper_compute_type,
                default_language=config.language,
            ),
        )
    else:
        stt = MoonshineSTT()
    stt.warmup()

    # LLM
    llm = OllamaLLM(
        model=config.llm.model,
        keep_alive=config.llm.keep_alive,
        ollama_host=config.llm.ollama_host,
    )
    llm.warmup()

    # TTS
    tts = KokoroTTS(
        voice=config.tts.voice,
        speed=config.tts.speed,
        skip_voice_check=config.tts.skip_voice_check,
    )
    tts.warmup()

    handler = VoiceHandler(config, _stt=stt, _llm=llm, _tts=tts)
    logger.info("vaak agent ready.")
    return handler


def attach_app_endpoints(app: FastAPI, handler: VoiceHandler) -> None:
    """Attach health, readiness, auth middleware, and shutdown hooks to a FastAPI app."""
    config = handler._config

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        token = config.auth_token
        public_paths = {"/health", "/ready", "/docs", "/openapi.json", "/redoc"}
        if token and request.url.path not in public_paths:
            auth_header = request.headers.get("Authorization")
            if not auth_header or not auth_header.startswith("Bearer "):
                return JSONResponse(status_code=401, content={"error": "unauthorized"})
            req_token = auth_header[len("Bearer ") :].strip()
            if req_token != token:
                return JSONResponse(status_code=401, content={"error": "unauthorized"})
        return await call_next(request)

    @app.get("/health")
    def health_check() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return STORE.metrics()

    @app.get("/traces")
    def traces() -> list[dict]:
        return STORE.snapshot()

    @app.get("/configuration")
    def configuration() -> dict:
        result = config.model_dump(exclude={"auth_token", "system_prompt", "system_prompt_file"})
        result["runtime"] = {
            "os": platform.platform(),
            "monotonic_clock": time.get_clock_info("perf_counter").implementation,
        }
        result["model_info"] = {
            "stt": getattr(handler._stt, "model_info", None),
            "tts": getattr(handler._tts, "model_info", None),
            "vad": getattr(handler, "_vad_info", None),
        }
        return result

    @app.get("/ready")
    def ready_check() -> JSONResponse:
        try:
            check_ollama(config)
            return JSONResponse(status_code=200, content={"status": "ready"})
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={"status": "not ready", "error": f"ollama check failed: {exc}"},
            )

    @app.on_event("shutdown")
    def shutdown_event() -> None:
        """Gracefully drain active turns up to 5 seconds."""
        deadline = time.monotonic() + 5.0
        while handler.active_turns > 0 and time.monotonic() < deadline:
            time.sleep(0.1)


def create_app(handler: VoiceHandler, stream: Stream | None = None) -> FastAPI:
    """Create FastAPI application with health checks, auth middleware, and WebRTC stream."""
    app = FastAPI(title="vaak voice agent", version="0.5.0")
    attach_app_endpoints(app, handler)
    stream = stream or handler.build_stream()
    stream.mount(app)
    app.add_middleware(AudioTraceMiddleware, stream=stream)
    app.add_middleware(StreamCleanupMiddleware, stream=stream)
    return app
