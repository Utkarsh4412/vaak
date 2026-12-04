# ruff: noqa: E402
"""Loopback-only experiment server with shared speech models and explicit faults."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import uvicorn
from fastapi import FastAPI

from vaak.agent import VoiceHandler, build_agent, create_app
from vaak.config import AgentConfig
from vaak.llm.ollama import OllamaLLM


def main():
    config = AgentConfig(llm={"max_tokens": 60, "temperature": 0})
    checkpoint("experiment-server-models", "before-heavy")
    baseline = build_agent(config)
    checkpoint("experiment-server-models", "after-heavy")
    app = FastAPI()
    source = {
        "startup_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "startup_dirty": subprocess.check_output(
            ["git", "status", "--porcelain"], text=True
        ).strip(),
        "source_sha256": {
            str(path).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path("vaak").rglob("*.py")
        },
    }
    # All arms use the production transport and pipeline with the same speech
    # model objects. Fault arms are explicit connection/model failures.
    for path, changes in [
        ("/baseline", {}),
        ("/loopback", {"ollama_host": "http://127.0.0.1:11434"}),
        ("/unavailable", {"ollama_host": "http://127.0.0.1:9"}),
        ("/missing-model", {"model": "vaak-absent-test-model:missing"}),
    ]:
        arm_config = config.model_copy(update={"llm": config.llm.model_copy(update=changes)})
        handler = VoiceHandler(
            arm_config,
            _stt=baseline._stt,
            _tts=baseline._tts,
            _llm=OllamaLLM(model=arm_config.llm.model, ollama_host=arm_config.llm.ollama_host),
        )
        arm_app = create_app(handler, handler.build_stream())

        @arm_app.get("/experiment-source")
        def experiment_source():
            return source

        app.mount(path, arm_app)
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")


if __name__ == "__main__":
    checkpoint("experiment-server", "start")
    try:
        main()
    finally:
        checkpoint("experiment-server", "end")
