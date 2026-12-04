# vaak

A local voice agent using speech detection, Moonshine or Faster-Whisper, Ollama, and Kokoro. Models and inference run on the laptop.

Untouched English recorded-speech test on an RTX 3050 laptop: **5.90 s p50**, **9.09 s p95** from detected speech end to first received audio, **15/15 successful turns**. Offline replay completes 9/9 turns with sampled peak VRAM of 1533 MiB. Hindi remains experimental.

![Recorded input and agent audio replay](assets/demo-heldout.gif)

    ./scripts/run.ps1

[Raw test turns and configuration](results/optimization/heldout-loopback-20261205/manifest.json) · [Per-turn CSV](results/optimization/heldout-loopback-20261205/turns.csv) · [Summary](results/optimization/heldout-loopback-20261205/summary.json) · [Five engineering evidence answers](results/verification/engineering-evidence-20261205.json)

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

The current native default is evaluated on five untouched English FLEURS test clips (rows 10–14), each repeated three times. These clips are disjoint from the language evaluation and development inputs. Each arm has a separate development-audio warm-up, retained and excluded. The client paces recorded audio over loopback WebSocket; Silero v6 derives speech end with padding disabled.

Configuration: llama3.2:1b, max_tokens 60, temperature 0, Moonshine base float CPU and Kokoro af_heart CPU. Manifests include exact source, versions, model identity, hardware and clip hashes.

| Current default stage | p50 ms | p95 ms |
|---|---:|---:|
| Speech end to first received audio | 5901.0 | 9088.3 |
| Context assembly | 1.5 | 2.2 |
| Endpoint to STT start | 17.3 | 23.6 |
| Endpointing and transport remainder | 616.3 | 1080.0 |
| First token to sentence ready | 219.7 | 413.5 |
| LLM first token | 2330.5 | 2360.8 |
| PCM to outbound payload | 5.1 | 7.9 |
| STT | 576.1 | 761.3 |
| First sentence TTS | 2621.3 | 5333.0 |

Observed range: 4746.1–9240.7 ms. Failed measured turns: 0/15. [Raw stages, all outcomes and resource samples](results/optimization/heldout-loopback-20261205/summary.json).

The first-release development baseline was 4624.4 ms p50 and 5701.0 ms p95 over nine successful turns on three validation clips. It remains in [its original report](results/latency/native-v6-20261204/summary.json), with the [original replay](assets/demo.gif). The headline now uses the untouched test set rather than those development clips.

### A measured optimization that was rejected

The largest first-release stage was LLM first-token latency. A fresh-connection probe found a localhost connection delay; the paired experiment changes only the hostname to 127.0.0.1, with identical models and shared speech objects. AB/BA order alternates within clip and repeat. The [retention protocol](results/optimization/protocol-20261205.json) was saved before inference observations.

| Held-out arm | Successful/requested | p50 ms | p95 ms |
|---|---:|---:|---:|
| localhost, current default | 15/15 | 5901.0 | 9088.3 |
| explicit IPv4, rejected candidate | 15/15 | 3876.6 | 7016.6 |

Held-out mean paired reduction is 2054.1 ms, with independent-clip bootstrap 95% interval [1862.1, 2220.2] ms. The production default stays unchanged: the development experiment failed its predeclared exact-output guard in three of nine pairs. Waveform differences do not establish different words or degraded intelligibility; no post-hoc guard replaces the original rule. The independent test report cannot reverse that failed development gate.

[Development decision and raw pairs](results/optimization/development-decision-20261205.json) · [Waveform diagnostics](results/optimization/development-output-diagnostics-20261205.json) · [Connection probe](results/optimization/connection-probe-20261205/manifest.json) · [Held-out outcomes](results/optimization/heldout-loopback-20261205/summary.json) · [Reproduction commands](benchmarks/README.md#paired-endpoint-comparison).

Earlier failed real-audio probes remain under results/latency/native-smoke-20261204, native-isolated-smoke-20261204 and native-context-smoke-20261204. The historical sleep-adapter concurrency runs, harmonic fixtures and incomplete-provenance quality reports remain under benchmarks/, labeled in [the experiment guide](benchmarks/README.md#historical-artifacts).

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

The current-default capacity check qualifies **1 sessions** under the predeclared **6 s p95** target. It uses three development clips, three cohorts per load, an excluded warm-up, and ascending loads that stop after the first target miss. Capacity is the largest tested continuous qualifying prefix; untested higher loads are not estimated. All requested clients remain in the denominator.

| Concurrent sessions | Requested turns | Complete turns | p95 ms | Meets target |
|---|---:|---:|---:|---|
| 1 | 3 | 3 | 5819.2 | Yes |
| 2 | 6 | 6 | 7951.0 | No |

[Current protocol](results/load/current-default-protocol-20261205.json) · [Current manifest and raw turns](results/load/current-default-20261205/manifest.json) · [Current report and resources](results/load/current-default-20261205/summary.json). The earlier full sweep tested one through five sessions, qualified zero, and completed 12/15 turns at load five. [Full earlier curve, failures and memory use](results/load/cleanup-fixed-20261204/summary.json).

At the qualifying one-session level, sampled peak app-process-tree RSS is 2.48 GiB, total host RAM used is 13.16 GiB, and device VRAM is 1761 MiB. Resource scope is defined in Limitations and the raw report.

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
    ./scripts/benchmark.ps1 -Suite load --stop-after-target-miss --url http://127.0.0.1:7860/baseline --server-pid $serverProcessId --output results/load/reproduction --audio-dir docs/runtime/load-reproduction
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

## Inspect and reproduce the evidence

The [engineering evidence index](results/verification/engineering-evidence-20261205.json) answers the first five review questions: response latency and its bottleneck, supported-language errors, session capacity and memory, interruption delay, and isolated offline execution. It recomputes the aggregates from raw records, including failed French synthesis and every requested load client.

    . ./scripts/environment.ps1
    uv run --group benchmark python -m benchmarks.audit_evidence --latency results/optimization/heldout-loopback-20261205 --arm baseline --languages results/languages/fleurs-small-20261204 results/languages/french-fixed-20261204 --load results/load/current-default-20261205 --barge-in results/barge-in/speech-onset-20261204 --offline results/offline/internal-network-namespace-20261205 --output results/verification/evidence-reproduction.json
    uv run --group benchmark python -m benchmarks.render_replay --run results/optimization/heldout-loopback-20261205 --dataset-dir docs/runtime/datasets/fleurs-heldout --audio-dir docs/runtime/paired-heldout --trial-id repeat0-clip0-baseline --output assets/demo-reproduction.gif --provenance results/verification/demo-reproduction.json

The demo selects the first measured baseline turn, without ranking by latency. It is a waveform replay aligned to the captured payload timestamp. [Source, audio hashes and rendering configuration](results/verification/demo-heldout-20261205.json). The [integrity record](results/verification/demo-source-integrity-20261205.json) binds the original Windows capture hash to the committed Git blob and verifies unchanged parsed rows across line-ending normalization.

## Next steps

Diagnose the paired waveform differences before adopting the faster connection setting. Expand the untouched speech corpus and add independent human or recognizer checks for Hindi. Improve noisy-speech handling and resolve the forced container stop, then repeat the fixed-target capacity test. Measure microphone-to-speaker behavior and nonlocal WebRTC separately.

## Development

    . ./scripts/environment.ps1
    uv run pytest
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy vaak

Tests have a per-test deadline covering setup, execution and teardown. CI runs the full suite under a job timeout. Set VAAK_AUTH_TOKEN for HTTP API bearer authentication. Audit transcript logging is disabled by default.

## Limitations

The latency sample covers five English test utterances with three repeats and local WebSocket transport. Speech boundaries are detector-derived. Browser microphone capture, acoustic loopback and nonlocal WebRTC network jitter have not been measured. Stage percentiles are computed independently. The language evaluation has ten test clips per path and uses the same recognizer for reference-speech TTS round trips. It does not establish human intelligibility or factual answer quality. Live routing uses the configured session language and requires explicit multilingual STT selection. Barge-in timing uses the PortAudio-reported device DAC clock and one development utterance with three matched repeats. Host RAM and device VRAM are sampled and include other applications. Small per-load cohorts constrain the capacity conclusion. Noisy speech may receive no reply. The offline app reports graceful server shutdown but requires forced container termination after the stop deadline; its post-stop log and state are retained. Spanish and Hinglish have routing/voice mappings but are outside this dataset evaluation. Current evidence and failed attempts are linked above.

## License

MIT. See LICENSE and LICENSES.md for upstream and model attribution.
