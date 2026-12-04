"""
vaak/cli.py — CLI entry point for the `vaak` command.

Registered in pyproject.toml as:
  [project.scripts]
  vaak = "vaak.cli:main"

Usage:
  uv run vaak [options]

All options mirror the original interface so existing
invocations keep working.
"""

from __future__ import annotations

import argparse
import sys

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402
from loguru import logger  # noqa: E402

from vaak.agent import StartupError, build_agent, create_app, prepare_ollama  # noqa: E402
from vaak.config import load_config  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vaak",
        description=(
            "Local-first multilingual real-time voice agent. "
            "Streams audio via WebRTC: Moonshine STT -> Ollama LLM -> Kokoro TTS."
        ),
    )
    p.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="Path to YAML config file (default: config.yaml in cwd).",
    )
    p.add_argument("--model", help="Override Ollama model name (e.g. llama3.2:1b).")
    p.add_argument(
        "--prepare",
        action="store_true",
        help="Start local Ollama when needed and provision the selected model.",
    )
    p.add_argument(
        "--system-prompt",
        metavar="FILE",
        help="Path to a .txt file containing the system prompt.",
    )
    p.add_argument("--max-tokens", type=int, help="Max tokens for LLM generation.")
    p.add_argument("--temperature", type=float, help="Sampling temperature (0–2).")
    p.add_argument("--top-p", type=float, help="Nucleus sampling top-p (0–1).")
    p.add_argument(
        "--language",
        choices=["en", "en-gb", "hi", "hi-en", "es", "fr"],
        help="Session language (default: en).",
    )
    p.add_argument(
        "--stt-backend",
        choices=["moonshine", "faster_whisper"],
        help="STT backend to use (default: moonshine).",
    )
    p.add_argument("--phone", action="store_true", help="Use FastRTC phone interface.")
    p.add_argument("--share", action="store_true", help="Create a Gradio public link.")
    p.add_argument("--server-name", help="Gradio server name (e.g. 0.0.0.0).")
    p.add_argument(
        "--skip-voice-check",
        action="store_true",
        help="Skip Kokoro voice validation at startup (useful if model not downloaded).",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return p


def main(argv: list[str] | None = None) -> None:
    """Entry point for `uv run vaak`."""
    args = _build_parser().parse_args(argv)

    # Configure loguru
    logger.remove()
    logger.add(sys.stderr, level=args.log_level)

    # Build CLI overrides dict — only non-None values override the config
    cli_overrides: dict = {}
    if args.model:
        cli_overrides.setdefault("llm", {})["model"] = args.model
    if args.max_tokens is not None:
        cli_overrides.setdefault("llm", {})["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        cli_overrides.setdefault("llm", {})["temperature"] = args.temperature
    if args.top_p is not None:
        cli_overrides.setdefault("llm", {})["top_p"] = args.top_p
    if args.language:
        cli_overrides["language"] = args.language
    if args.stt_backend:
        cli_overrides.setdefault("stt", {})["backend"] = args.stt_backend
    if args.system_prompt:
        cli_overrides["system_prompt_file"] = args.system_prompt
    if args.share:
        cli_overrides["share"] = True
    if args.phone:
        cli_overrides["phone"] = True
    if args.server_name:
        cli_overrides["host"] = args.server_name
    if args.skip_voice_check:
        cli_overrides.setdefault("tts", {})["skip_voice_check"] = True
    if args.log_level:
        cli_overrides["log_level"] = args.log_level

    config = load_config(config_path=args.config, cli_overrides=cli_overrides)
    if sys.platform == "win32":
        checkpoint("native-model-initialization", "before-heavy")
    try:
        if args.prepare:
            prepare_ollama(config)
        handler = build_agent(config)
        stream = handler.build_stream()
    except StartupError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from None
    except Exception:
        logger.error(
            "Startup failed. Check the local Ollama service and configured model, "
            "STT weights, Kokoro weights and voice, and VAD weights in HF_HOME."
        )
        raise SystemExit(1) from None
    finally:
        if sys.platform == "win32":
            checkpoint("native-model-initialization", "after-heavy")

    if config.phone:
        logger.info("Starting phone interface…")
        stream.fastphone()
    else:
        logger.info(f"Starting web interface on {config.host}:{config.port} …")
        if config.share:
            stream.ui.launch(share=True, server_name=config.host, server_port=config.port)
        else:
            app = create_app(handler, stream)
            app = gr.mount_gradio_app(app, stream.ui, path="/")
            uvicorn.run(app, host=config.host, port=config.port, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
