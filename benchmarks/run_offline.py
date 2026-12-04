# ruff: noqa: E402
"""Verify cached local inference on a Docker network with external routing disabled."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import psutil

from benchmarks.evidence import sha256
from benchmarks.resources import ResourceSampler, summarize_resources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--app-image", default="vaak:benchmark")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    root = Path.cwd()
    relative_output = output.resolve().relative_to(root).as_posix()
    audio_dir = root / "docs/runtime/offline-audio" / args.name
    audio_dir.mkdir(parents=True, exist_ok=True)
    commands = []

    def run(command, *, required=True, timeout=120):
        checkpoint("E-offline-command", "before-heavy")
        start = time.perf_counter_ns()
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        row = {
            "command": command,
            "exit_code": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "start_ns": start,
            "end_ns": time.perf_counter_ns(),
        }
        commands.append(row)
        (output / "commands.json").write_text(json.dumps(commands, indent=2))
        checkpoint("E-offline-command", "after-heavy")
        if required and result.returncode:
            raise RuntimeError("Offline command failed; see saved command record")
        return result

    app, model = args.name + "-app", args.name + "-model"
    network = args.name + "-internal"
    info = {
        "date": datetime.now(UTC).isoformat(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": subprocess.check_output(["git", "status", "--porcelain"], text=True),
        "hardware": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "ram_bytes": psutil.virtual_memory().total,
            "gpu": subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip(),
        },
        "protocol": "cached app and model images, dedicated Docker internal bridge with no external gateway; replay client executes inside the app container namespace; no host port forwarding or image pulls; continuous host RAM/device VRAM samples; containers stopped after experiment and retained",
        "measurement_scope": "host RAM and device VRAM include other applications; Docker memory snapshots are retained separately; only this project's normal containers must be stopped before this run",
        "source_sha256": {
            str(path).replace("\\", "/"): sha256(path) for path in Path("vaak").rglob("*.py")
        },
        "benchmark_source_sha256": {
            str(path).replace("\\", "/"): sha256(path) for path in Path("benchmarks").glob("*.py")
        },
    }
    (output / "manifest.json").write_text(json.dumps(info, indent=2))
    created = []
    try:
        run(
            [
                "docker",
                "info",
                "--format",
                "{{json .NCPU}} {{json .MemTotal}} {{json .Driver}} {{json .DockerRootDir}}",
            ]
        )
        for image in [args.app_image, "ollama/ollama:0.40.18"]:
            run(["docker", "image", "inspect", "--format", "{{.Id}} {{json .RepoDigests}}", image])
        run(["docker", "network", "create", "--internal", network])
        run(
            [
                "docker",
                "run",
                "--pull=never",
                "-d",
                "--name",
                model,
                "--network",
                network,
                "--network-alias",
                "ollama",
                "--gpus",
                "all",
                "-e",
                "OLLAMA_HOST=0.0.0.0:11434",
                "-v",
                os.environ["OLLAMA_MODELS"] + ":/root/.ollama/models",
                "ollama/ollama:0.40.18",
            ]
        )
        created.append(model)
        run(
            [
                "docker",
                "run",
                "--pull=never",
                "-d",
                "--name",
                app,
                "--network",
                network,
                "--gpus",
                "all",
                "-e",
                "VAAK_LLM_HOST=http://ollama:11434",
                "-e",
                "HF_HOME=/data/hf",
                "-e",
                "HF_HUB_OFFLINE=1",
                "-e",
                "GRADIO_ANALYTICS_ENABLED=False",
                "-e",
                "VAAK_BENCHMARK_COMMIT=" + info["commit"],
                "-e",
                "VAAK_BENCHMARK_DIRTY=" + info["dirty"],
                "-v",
                os.environ["HF_HOME"] + ":/data/hf",
                "-v",
                os.environ["XDG_CACHE_HOME"] + "/docker-runtime:/data/cache",
                "-v",
                str(root / "vaak") + ":/app/vaak:ro",
                "-v",
                str(root / "benchmarks") + ":/app/benchmarks:ro",
                "-v",
                str(root / "results") + ":/app/results",
                "-v",
                str(root / "docs/runtime/datasets/fleurs") + ":/data/dataset:ro",
                "-v",
                str(audio_dir) + ":/data/audio",
                args.app_image,
                "python",
                "-m",
                "vaak.cli",
                "--server-name",
                "0.0.0.0",
                "--max-tokens",
                "60",
                "--temperature",
                "0",
            ]
        )
        created.append(app)
        with ResourceSampler(output / "resources.jsonl") as sampler:
            sampler.phase = "startup"
            # Wait on the image's existing health event rather than guessing a
            # startup duration or issuing a client-side readiness polling loop.
            started = datetime.now(UTC)
            listener = subprocess.Popen(
                [
                    "docker",
                    "events",
                    "--since",
                    started.isoformat(),
                    "--filter",
                    "container=" + app,
                    "--filter",
                    "event=health_status",
                    "--format",
                    "{{json .}}",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf8",
            )
            timer = threading.Timer(240, listener.terminate)
            timer.daemon = True
            events = []
            healthy = False
            timer.start()
            try:
                for line in listener.stdout:
                    event = json.loads(line)
                    events.append(event)
                    if event.get("Action") == "health_status: healthy":
                        healthy = True
                        break
            finally:
                timer.cancel()
                listener.terminate()
                listener.wait(timeout=5)
                (output / "health-events.json").write_text(
                    json.dumps(
                        {
                            "wait_started": started.isoformat(),
                            "timeout_seconds": 240,
                            "healthy": healthy,
                            "events": events,
                        },
                        indent=2,
                    )
                )
            if not healthy:
                raise RuntimeError("Offline app did not become healthy within the saved deadline")
            run(["docker", "network", "inspect", network])
            for container in [app, model]:
                run(
                    [
                        "docker",
                        "inspect",
                        "--format",
                        "{{.Image}} {{json .NetworkSettings.Networks}}",
                        container,
                    ]
                )
            probe = "import json,socket; s=socket.socket(); s.settimeout(3); result=s.connect_ex(('1.1.1.1',80)); print(json.dumps({'external_ip':'1.1.1.1','port':80,'connect_ex':result,'connected':result==0})); s.close(); raise SystemExit(1 if result==0 else 0)"
            run(["docker", "exec", app, "python", "-c", probe])
            endpoint_probe = (
                "import json,urllib.request; result={}; "
                + "\nfor path in ['health','ready','configuration']:\n with urllib.request.urlopen('http://127.0.0.1:7860/'+path,timeout=10) as response: result[path]={'status':response.status,'body':json.load(response)}\nprint(json.dumps(result))"
            )
            response = run(["docker", "exec", app, "python", "-c", endpoint_probe])
            endpoints = json.loads(response.stdout)
            (output / "endpoints.json").write_text(json.dumps(endpoints, indent=2))
            if endpoints["ready"]["status"] != 200:
                raise RuntimeError("Offline app not ready")
            sampler.phase = "voice-replay"
            run(
                [
                    "docker",
                    "exec",
                    app,
                    "python",
                    "-m",
                    "benchmarks.run_latency",
                    "--url",
                    "http://127.0.0.1:7860",
                    "--ollama-url",
                    "http://ollama:11434",
                    "--dataset",
                    "/data/dataset/en_us.json",
                    "--output",
                    "/app/" + relative_output + "/latency",
                    "--audio-dir",
                    "/data/audio",
                    "--clips",
                    "3",
                    "--repeats",
                    "3",
                ],
                timeout=1800,
            )
            run(["docker", "stats", "--no-stream", "--format", "{{json .}}", app, model])
        summary = {
            "external_connection_blocked": True,
            "latency": json.loads((output / "latency/summary.json").read_text()),
            "resources": summarize_resources(output / "resources.jsonl"),
            "images_pulled": False,
            "network": network,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        for container in created:
            run(["docker", "logs", "--tail", "120", container], required=False)
            run(["docker", "stop", container], required=False)
            run(["docker", "inspect", "--format", "{{json .State}}", container], required=False)


if __name__ == "__main__":
    checkpoint("E-offline", "start")
    try:
        main()
    finally:
        checkpoint("E-offline", "end")
