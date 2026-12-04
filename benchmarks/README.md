# Speech latency experiments

## Recorded speech

Use scripts/environment.ps1 to select D: caches, then install the benchmark group.

    uv sync --frozen --group benchmark
    uv run --group benchmark python benchmarks/fetch_fleurs.py --languages en_us

Start the native server in another PowerShell window.

    ./scripts/run.ps1 --max-tokens 60 --temperature 0

Run the paced audio client.

    ./scripts/benchmark.ps1 --dataset docs/runtime/datasets/fleurs/en_us.json --output results/latency/reproduction --audio-dir docs/runtime/reproduction

The reference run is results/latency/native-v6-20261204. Its manifest records the exact commit, configuration, model cache revisions, package versions, hardware and dataset selection. Raw turns retain warm-up rows and failed attempts. Stage intervals come from server timestamps. Overall latency uses client timestamps from VAD-derived speech end to receipt of the first nonempty audio payload.

The downloader pins Google FLEURS Parquet revision 168de341b3db6859a9bac1c50a2ef5e3b47647e0 and stores audio in ignored local storage. Validation clips are development inputs. Test clips are reserved for subsequent evaluation. The client uses narrowband mu-law input through FastRTC's WebSocket API and records its actual output locally.

The harness rejects premature endpoints, incomplete turns, missing timestamps and silent responses. Each output directory is created once. Percentiles use NumPy's default linear interpolation over successful measured turns. Failure counts and observed spread accompany the percentiles.

## Historical artifacts

The older files remain available for audit.

- bench_concurrent.py uses fixed sleeps in simulated STT, LLM and TTS adapters. load_20261015.json is a simulation timing report.
- generate_fixtures.py creates harmonic signals. The committed WAV fixtures contain synthetic tones.
- baseline_20261019.json and streaming_20261019.json lack per-turn rows and explicit adapter identities. Their metadata reports an unavailable Ollama instance. Their original performance claims have incomplete provenance.
- llm_eval_20261019.json has no accompanying evaluator or per-prompt raw outputs. Its language-quality scores are unverified.
- bench_pipeline.py now raises on live-model initialization failure and on missing language fixtures. Explicit simulated runs identify their adapters in the output.

Current headline measurements use run_latency.py with public recorded speech. The original artifacts are linked for traceability.

## Attribution

FLEURS is published by Google under CC BY 4.0. Dataset references and clip hashes are included in each run manifest. [Dataset card](https://huggingface.co/datasets/google/fleurs)

## Paired endpoint comparison

`serve_experiments` shares the speech models across two otherwise identical configurations. The baseline uses localhost:11434 and the candidate uses 127.0.0.1:11434. The protocol was saved before inference in [the prospective record](../results/optimization/protocol-20261205.json). One development warm-up per arm is excluded; clip/repeat pairs alternate AB/BA order. Each attempted turn, complete output WAV hash, source configuration and resource sample is retained. Audio is kept in ignored D: storage.

The [development decision](../results/optimization/development-decision-20261205.json) rejects adoption because three paired output recordings differ. A shorter connection time does not override that guard. The untouched test comparison uses frozen settings solely to report generalization. Its results cannot reverse the failed development gate.

Run the experiment server in one window, then in another:

    . ./scripts/environment.ps1
    $serverProcessId = (Get-NetTCPConnection -LocalPort 7860 -State Listen | Select-Object -First 1).OwningProcess
    ./scripts/benchmark.ps1 -Suite paired --dataset docs/runtime/datasets/fleurs/en_us.json --split validation --clips 3 --repeats 3 --server-pid $serverProcessId --output results/optimization/development-reproduction --audio-dir docs/runtime/paired-development-reproduction
    uv run --group benchmark python -m benchmarks.fetch_fleurs --languages en_us --directory docs/runtime/datasets/fleurs-heldout --development-count 0 --evaluation-count 5 --evaluation-offset 10
    ./scripts/benchmark.ps1 -Suite paired --dataset docs/runtime/datasets/fleurs-heldout/en_us.json --split test --clips 5 --repeats 3 --warmup-audio docs/runtime/datasets/fleurs/en_us-validation-0.wav --server-pid $serverProcessId --output results/optimization/heldout-reproduction --audio-dir docs/runtime/paired-heldout-reproduction

Use development results to freeze an experiment before observing test outputs. The independent-clip bootstrap is computed from mean paired reductions per clip, with repeated turns nested within each clip. Percentile intervals and all outcomes remain in each summary. Waveform equality checks output preservation, not answer correctness or human speech quality.

## Evidence and demo reproduction

`audit_evidence.py` recomputes the published percentiles, language edit counts, load capacity and censoring-aware interruption report from raw rows. It writes five engineering questions and their source files into a single JSON index. Run with the paths shown in the repository README. It fails if any aggregate disagrees.

`render_replay.py` renders captured input and output waveforms aligned to the recorded first-payload time. It saves clip/audio/result/GIF hashes and the actual source manifest alongside the animation. This is a recorded-audio replay, not a browser microphone or screen capture. Choose a trial explicitly; never choose it by minimum latency.
