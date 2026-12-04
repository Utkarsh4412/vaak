# Voice AI Agent

[![CI](https://github.com/Utkarsh4412/vaak/actions/workflows/ci.yml/badge.svg)](https://github.com/Utkarsh4412/vaak/actions/workflows/ci.yml)

An object-oriented, local voice chat agent built on FastRTC, Ollama, and Kokoro. 
This agent acts as a virtual conversational partner that runs 100% locally on your machine.

## Multilingual Support

vaak supports multi-turn conversations in English, Hindi, Hinglish, Spanish, and French with automatic voice selection and language routing:

| Language | Code | Default STT | Default TTS Voice | Notes |
|---|---|---|---|---|
| English (US) | `en` | Moonshine (fast path) | `af_heart` | Low-latency English baseline |
| English (UK) | `en-gb` | Moonshine | `bf_emma` | British English female voice |
| Hindi | `hi` | Faster-Whisper (`small` int8) | `hf_alpha` | Full Hindi STT + Kokoro Hindi TTS |
| Hinglish | `hi-en` | Moonshine / Faster-Whisper | `hf_alpha` | Conversational Latin-script Hinglish with Hindi TTS |
| Spanish | `es` | Faster-Whisper | `ef_dora` | Spanish female voice |
| French | `fr` | Faster-Whisper | `ff_siwis` | French female voice |

### Running in Hindi or Hinglish

```powershell
# Hindi conversation (Faster-Whisper STT + Kokoro Hindi voice)
uv run vaak --language hi

# Hinglish conversation (Natural Latin-script mix of Hindi & English)
uv run vaak --language hi-en
```

## Architecture Highlights
- **Object-Oriented Design**: Encapsulates state into a session handler to safely support multiple concurrent WebRTC stream sessions without memory bleed.
- **Streaming Pipeline & Barge-In**: Sentence-chunked token streaming ensures first audio plays before LLM reply finishes; mid-turn barge-in detection cancels TTS immediately.
- **Summarizing Memory**: Automatically condenses older conversation turns into structured summaries (`summarize_threshold`, default 6) to prevent context overflow.
- **Concurrency & Capacity Control**: Thread-safe semaphore enforces `max_concurrent_sessions`, returning an immediate pulsed busy response when at capacity.
- **Robust Configuration**: Supports overlapping configuration through defaults, YAML config files, and CLI arguments.
- **Performance Logging**: Implements precise `perf_counter` timing for STT, LLM TTFT, and TTS chunks.

## Concurrency & Load Benchmarks

vaak manages multi-user WebRTC calls with a thread-safe concurrency semaphore (`max_concurrent_sessions`, default 4). When capacity is saturated, incoming calls receive an immediate busy response within 200 ms to protect audio stream latency.

Historical simulated Time-To-First-Audio (TTFA) timings from
`benchmarks/results/load_20261015.json` are preserved below. The driver in
`benchmarks/bench_concurrent.py` uses fixed sleeps in simulated STT, LLM and TTS
adapters with dummy audio. Real-model latency and capacity remain unmeasured.

| Concurrent Sessions (N) | TTFA p50 | TTFA p95 | Result |
|---|---|---|---|
| 1 | 151.8 ms | 151.8 ms | Serving |
| 2 | 151.8 ms | 152.0 ms | Serving |
| 4 | 152.2 ms | 152.6 ms | Serving |
| > 4 (at capacity) | < 5 ms | < 10 ms | Busy tone response |

Run the simulated concurrency harness:
```powershell
uv run python benchmarks/bench_concurrent.py --n 1 2 4 --reps 3
```

## Setup

1. Install [uv](https://github.com/astral-sh/uv) and [Ollama](https://ollama.ai/).
2. Clone the repo and navigate to the directory.
3. Install dependencies:
   ```powershell
   uv sync
   ```
4. Download the base language model:
   ```powershell
   ollama pull llama3.2:1b
   ```

## Usage

```powershell
# Standard local web UI
uv run vaak

# Public sharing via Gradio
uv run vaak --share

# Phone interface (experimental)
uv run vaak --phone
```

### Advanced Configuration

You can provide a `config.yaml` file (see `config.example.yaml`) or use CLI flags to override behavior:

| Flag | Description |
|---|---|
| `--model` | Ollama model to use (default: llama3.2:1b) |
| `--config` | Path to YAML config |
| `--language` | Language code (`en`, `hi`, `hi-en`, `es`, `fr`) |
| `--system-prompt` | Path to system prompt txt |
| `--max-tokens` | Max completion tokens |
| `--temperature` | Sampling temperature |
| `--log-level` | Console logging verbosity |

## Docker Deployment Runbook

Deploy the complete stack (vaak app + Ollama) with Docker and Docker Compose:

### 1. Start Services
```bash
docker compose up -d
```

### 2. Pull Language Models into Ollama
```bash
docker exec -it vaak-ollama ollama pull llama3.2:1b
```

### 3. Verify Health & Readiness
```bash
# Health check (unconditional liveness)
curl -s http://localhost:7860/health
# Response: {"status":"ok"}

# Readiness check (verifies Ollama connectivity)
curl -s http://localhost:7860/ready
# Response: {"status":"ready"}
```

### 4. Configuration via Environment Variables

All settings can be configured via environment variables:
- `VAAK_AUTH_TOKEN`: Optional Bearer token for API protection. When set, requests must pass `Authorization: Bearer <token>`.
- `VAAK_HOST`: Listen interface (default `0.0.0.0`).
- `VAAK_PORT`: Listen port (default `7860`).
- `VAAK_LLM_HOST`: Ollama server URL (e.g. `http://ollama:11434`).
- `VAAK_AUDIT_LOG`: Set to `true` to persist audio transcripts (default `false` for privacy).
- `VAAK_MAX_CONCURRENT`: Maximum concurrent WebRTC sessions (default `4`).

### 5. Graceful Shutdown
```bash
docker compose stop
```
The application drains in-flight audio turns (up to 5 seconds) before terminating.



## Development

Install dev dependencies and pre-commit hooks:
```powershell
uv sync
uv run pre-commit install
```

Lint:
```powershell
uv run ruff check .
```

Format:
```powershell
uv run ruff format .
```

Type-check:
```powershell
uv run mypy vaak
```

Run tests:
```powershell
uv run pytest
```

Run tests with coverage:
```powershell
uv run pytest --cov=vaak --cov-report=term-missing
```

## License
MIT License
