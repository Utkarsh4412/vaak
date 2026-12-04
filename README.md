# vaak

A local voice agent using speech detection, Moonshine or Faster-Whisper, Ollama, and Kokoro. Models and inference run on the laptop.

Recorded-speech baseline on an RTX 3050 laptop — **4.62 s p50** and **5.70 s p95** from detected speech end to the first received audio payload. **9/9 successful measured turns.**

![Recorded input and agent audio replay](assets/demo.gif)

    ./scripts/run.ps1

[Raw turns and configuration](results/latency/native-v6-20261204/manifest.json) · [Per-turn CSV](results/latency/native-v6-20261204/turns.csv) · [Summary](results/latency/native-v6-20261204/summary.json)

## Run locally

Install uv and Ollama, clone the repository onto D:, then run the command above in PowerShell. Setup installs the locked dependencies, starts the local Ollama service when needed, provisions the selected model, warms the speech stack, and serves the UI at [http://127.0.0.1:7860](http://127.0.0.1:7860).

The target benchmark configuration is reproduced with

    ./scripts/run.ps1 --max-tokens 60 --temperature 0

The bootstrap selects D:/vaak-data for tool caches and temporary data and the existing D:/.ollama/models store. Disk boundaries are saved to results/free-space.jsonl. The guard stops below 5 GB on C: or 10 GB on D:. Below 8 GB on C:, it reports monitored folder growth.

### Docker

With Docker Desktop and NVIDIA GPU support available, start the app and Ollama with

    ./scripts/compose.ps1 up --build -d

The Docker UI is at [http://127.0.0.1:7861](http://127.0.0.1:7861). Compose provisions the model and mounts the configured D: caches. On Linux, docker compose up --build -d uses the relative cache directories shown in docker-compose.yml.

Health and dependency readiness are available at /health and /ready. /metrics exposes event counters, /traces exposes bounded turn timestamps, and /configuration exposes nonsecret runtime configuration.

## Architecture

```mermaid
flowchart LR
  A[Browser or WebSocket audio] --> B[Silero v6 endpoint detector]
  B --> C[STT]
  C --> D[Ollama token stream]
  D --> E[Sentence chunker]
  E --> F[Kokoro PCM]
  F --> G[Audio transport]
  B -.-> H[Structured traces and metrics]
  C -.-> H
  D -.-> H
  F -.-> H
  G -.-> H
```

Each connection owns its conversation history and cancellation state. Models and capacity counters are shared. Endpointing retains speech context across input windows. Empty or failed turns remain visible in the experiment artifacts.

## Recorded-speech results

The baseline uses the first three English FLEURS validation clips, one warm-up replay, and three repeats per clip. The client sends recorded audio at its original pace over the local WebSocket path. Speech end is derived by Silero v6 with padding disabled.

Configuration uses llama3.2:1b, max_tokens 60, temperature 0, Moonshine base float on CPU, and Kokoro af_heart on CPU. Package versions, model revisions, model placement, hardware and the source commit are recorded in the manifest.

| Measurement | p50 ms | p95 ms |
|---|---:|---:|
| Speech end to first audio payload | 4624.4 | 5701.0 |
| Context assembly | 1.0 | 1.8 |
| Endpoint to STT start | 15.7 | 28.9 |
| Endpointing and transport remainder | 529.8 | 1045.4 |
| First-token to sentence ready | 174.7 | 252.3 |
| LLM first token | 2358.9 | 2399.7 |
| PCM to outbound payload | 3.7 | 5.1 |
| STT | 326.4 | 872.9 |
| First sentence TTS | 1292.9 | 1686.0 |

Observed end-to-end range is 4388.7–5714.8 ms. Failed measured turns total 0. Warm-up rows are retained in turns.json and excluded from these aggregate percentiles.

Earlier failed real-audio probes are preserved under results/latency/native-smoke-20261204, native-isolated-smoke-20261204 and native-context-smoke-20261204. They document empty transcripts and premature endpoint decisions before the fixes.

The historical concurrency harness uses sleep-based adapters and its fixture WAVs are harmonics. Earlier pipeline and language reports have incomplete run provenance. These artifacts are retained under benchmarks/ and described in benchmarks/README.md.

## Reproduce the benchmark

Keep the native server running with the benchmark configuration, then use another PowerShell window

    . ./scripts/environment.ps1
    uv sync --frozen --group benchmark
    uv run --group benchmark python benchmarks/fetch_fleurs.py --languages en_us
    ./scripts/benchmark.ps1 --dataset docs/runtime/datasets/fleurs/en_us.json --output results/latency/reproduction --audio-dir docs/runtime/reproduction

Output directories are created once. Each run saves its manifest, checkpointed raw turns, JSON and CSV records, failed outcomes and aggregate stage statistics. Captured audio stays in ignored local storage.

FLEURS is distributed by Google under CC BY 4.0. The downloader pins the published Parquet revision and records clip identifiers and SHA-256 hashes. [Google FLEURS dataset and license](https://huggingface.co/datasets/google/fleurs).

## Development

    uv run pytest
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy vaak

Tests have a per-test deadline covering setup, execution and teardown. CI runs the full suite under a job timeout. Set VAAK_AUTH_TOKEN for HTTP API bearer authentication. Audit transcript logging is disabled by default.

## Limitations

The latency sample covers English development audio and local WebSocket transport. Speech boundaries are detector-derived. Browser microphone capture, audible playback and WebRTC network jitter need separate measurements. Stage percentiles are computed independently. Language quality, concurrent capacity, barge-in playout time and isolated offline resource measurements are follow-up work. Hindi, Hinglish, Spanish and French routes are implemented and require explicit multilingual STT configuration. Current evidence and failed attempts are linked above.

## License

MIT. See LICENSE and LICENSES.md for upstream and model attribution.
