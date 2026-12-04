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

## Language evaluation

FLEURS test audio, ten clips per language, Faster-Whisper small int8 CPU, llama3.2:1b and Kokoro. English and Hindi use the original run. French uses the corrected `fr-fr` phonemizer route. The complete failed French run remains available.

| Language | STT WER | STT CER | TTS round-trip WER | Acoustic ID | Complete turns |
|---|---:|---:|---:|---:|---:|
| English | 7.18% | 3.08% | 4.78% | 10/10 | 10/10 |
| Hindi | 60.67% | 26.01% | 47.94% | 10/10 | 10/10 |
| French | 15.28% | 7.38% | 9.72% | 10/10 | 10/10 |

Hindi is experimental. Its recognition and synthesized-speech round trip have high error rates despite successful language detection and audio turns.

[English/Hindi raw clips, errors, intervals and language-path timing](results/languages/fleurs-small-20261204/report.json) · [French corrected report](results/languages/french-fixed-20261204/report.json) · [Initial failed French trials](results/languages/fleurs-small-20261204/clips.jsonl) · [Capability audit](results/languages/fleurs-small-20261204/capabilities.json)

Each report includes reference denominators, clip-bootstrap 95% intervals, Wilson intervals for detection and measured latency spread. Language-path latency runs from a complete input buffer to the first PCM chunk. The separate live latency table above includes endpointing and transport.

Reproduce with

    . ./scripts/environment.ps1
    uv sync --frozen --group benchmark
    uv run --group benchmark python -m benchmarks.fetch_fleurs --languages en_us hi_in fr_fr
    uv run --group benchmark python -m benchmarks.evaluate_languages --output results/languages/reproduction --audio-dir docs/runtime/language-reproduction
    uv run --group benchmark python -m benchmarks.report_languages results/languages/reproduction

## Capacity, interruption and offline checks

The resource-instrumented native load sweep qualifies **0 sessions** under its predeclared **6 s p95** target. This run is slower than the earlier latency baseline. All requested clients remain in the denominator.

| Concurrent sessions | Requested turns | Complete turns | p95 ms | Meets target |
|---|---:|---:|---:|---|
| 1 | 3 | 3 | 7758.0 | No |
| 2 | 6 | 6 | 9682.9 | No |
| 3 | 9 | 9 | 11931.1 | No |
| 4 | 12 | 12 | 13871.7 | No |
| 5 | 15 | 12 | 20940.2 | No |

[Load manifest, raw turns and resource samples](results/load/cleanup-fixed-20261204/manifest.json) · [Load report](results/load/cleanup-fixed-20261204/summary.json)

Interruption tests replay user speech over WebRTC while the laptop output device plays the agent. Each interruption is paired with a no-interruption control, with alternating order. Queue clearing now occurs on detected speech onset, and pending interrupt audio survives generator reset. A disconnect regression cancels abandoned work and releases its session slot.

| Cancellation | Qualified pairs | Under target | p50 ms | p95 ms |
|---|---:|---:|---:|---:|
| Previous end-of-speech behavior | 3/3 | 0/3 | 5345.8 | 5592.4 |
| Speech-onset cancellation | 3/3 | 3/3 | 897.7 | 909.9 |

[Before raw callbacks and censoring-aware report](results/barge-in/cleanup-fixed-20261204/censoring-report.json) · [After raw callbacks and report](results/barge-in/speech-onset-20261204/summary.json)

The target is 1000 ms. A continuing control reply is right-censored at the observation boundary, never counted as a measured stop. Device underflows disqualify a cancellation claim.

The offline test completes **9/9** measured voice turns with app, model and replay client inside a Docker internal network. A direct external TCP probe is blocked, cached images are used without pulls, and model/data paths remain on D:.

| Offline resource observation | Measured value |
|---|---:|
| Sampled peak device VRAM | 1533 MiB |
| Sampled peak host RAM used | 13.20 GiB |
| Resource samples | 232 |

[Isolation commands, source, images and network](results/offline/internal-network-namespace-20261205/commands.json) · [Offline voice and resource report](results/offline/internal-network-namespace-20261205/summary.json)

Failure probes meet 6/7 defined checks. Silence, low noise, unavailable service, missing model, abrupt disconnect and recovery behave as expected. The noisy recorded-speech probe times out and remains a known failure. [Every probe and outcome](results/robustness/session-cleanup-20261204/summary.json).

The metrics endpoint exports bounded stage-duration histograms from actual server timestamps. Outbound WebSocket payloads carry the trace of their own queued PCM, including across resets and newer input notices.

Reproduce the session checks with the experiment server and a separate PowerShell window. Use a local Ollama service with the cached model, and stop other model deployments first.

    . ./scripts/environment.ps1
    uv run --group benchmark python -m benchmarks.serve_experiments

    $serverProcessId = (Get-NetTCPConnection -LocalPort 7860 -State Listen | Select-Object -First 1).OwningProcess
    ./scripts/benchmark.ps1 -Suite load --url http://127.0.0.1:7860/baseline --server-pid $serverProcessId --output results/load/reproduction --audio-dir docs/runtime/load-reproduction
    ./scripts/benchmark.ps1 -Suite barge-in --url http://127.0.0.1:7860/baseline --device 8 --output results/barge-in/reproduction --audio-dir docs/runtime/barge-reproduction
    ./scripts/benchmark.ps1 -Suite robustness --output results/robustness/reproduction --audio-dir docs/runtime/robust-reproduction

Select the local output device from `python -m sounddevice` on another machine. After stopping the native experiment server and unloading its model, reproduce offline isolation with

    docker build --pull=false -f Dockerfile.benchmark -t vaak:benchmark .
    ./scripts/benchmark.ps1 -Suite offline --output results/offline/reproduction --name vaak-offline-reproduction

## Reproduce the benchmark

Keep the native server running with the benchmark configuration, then use another PowerShell window

    . ./scripts/environment.ps1
    uv sync --frozen --group benchmark
    uv run --group benchmark python benchmarks/fetch_fleurs.py --languages en_us
    ./scripts/benchmark.ps1 --dataset docs/runtime/datasets/fleurs/en_us.json --output results/latency/reproduction --audio-dir docs/runtime/reproduction

Output directories are created once. Each run saves its manifest, checkpointed raw turns, JSON and CSV records, failed outcomes and aggregate stage statistics. Captured audio stays in ignored local storage.

FLEURS is distributed by Google under CC BY 4.0. The downloader pins the published Parquet revision and records clip identifiers and SHA-256 hashes. [Google FLEURS dataset and license](https://huggingface.co/datasets/google/fleurs).

## Development

    . ./scripts/environment.ps1
    uv run pytest
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy vaak

Tests have a per-test deadline covering setup, execution and teardown. CI runs the full suite under a job timeout. Set VAAK_AUTH_TOKEN for HTTP API bearer authentication. Audit transcript logging is disabled by default.

## Limitations

The latency sample covers English development audio and local WebSocket transport. Speech boundaries are detector-derived. Browser microphone capture, acoustic loopback and nonlocal WebRTC network jitter have not been measured. Stage percentiles are computed independently. The language evaluation has ten test clips per path and uses the same recognizer for reference-speech TTS round trips. It does not establish human intelligibility or factual answer quality. Live routing uses the configured session language and requires explicit multilingual STT selection. Barge-in timing uses the PortAudio-reported device DAC clock and one development utterance with three matched repeats. Host RAM and device VRAM are sampled and include other applications. The native load profile misses its prospective latency target. Noisy speech may receive no reply. The offline app reports graceful server shutdown but requires forced container termination after the stop deadline; its post-stop log and state are retained. Spanish and Hinglish have routing/voice mappings but are outside this dataset evaluation. Current evidence and failed attempts are linked above.

## License

MIT. See LICENSE and LICENSES.md for upstream and model attribution.
