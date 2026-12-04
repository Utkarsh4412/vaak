# ruff: noqa: E402
"""Run real audio through the built-in WebSocket transport and save every trial."""

from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from vaak.runtime import checkpoint, configure_runtime, source_revision

configure_runtime()

import httpx
import numpy as np
import psutil
import soundfile as sf
import websockets
from faster_whisper.vad import VadOptions, get_speech_timestamps
from scipy.signal import resample_poly


def disk_guard() -> dict:
    return checkpoint("latency-benchmark", "before-heavy")["free_bytes"]


def manifest(args) -> dict:
    commit = source_revision()
    if commit is None:
        raise RuntimeError("Benchmark requires Git provenance or a recorded host source revision")
    return {
        "date": datetime.now(UTC).isoformat(),
        "commit": commit,
        "dirty": os.environ.get("VAAK_BENCHMARK_DIRTY")
        if os.environ.get("VAAK_BENCHMARK_COMMIT")
        else subprocess.check_output(["git", "status", "--porcelain"], text=True),
        "source_provenance": "host runner revision plus recorded read-only source bind hashes"
        if os.environ.get("VAAK_BENCHMARK_COMMIT")
        else "local Git checkout",
        "config": vars(args),
        "agent_config": httpx.get(args.url + "/configuration", trust_env=False).json(),
        "versions": {
            p: version(p)
            for p in ("fastrtc", "ollama", "kokoro-onnx", "faster-whisper", "numpy", "websockets")
        },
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
        "models": httpx.get(args.ollama_url + "/api/tags", trust_env=False).json(),
        "hf_revisions": {
            str(path.parent.parent.name): path.read_text().strip()
            for path in Path(os.environ["HF_HOME"]).glob("hub/models--*/refs/main")
        },
        "model_placement": httpx.get(args.ollama_url + "/api/ps", trust_env=False).json(),
        "dataset": json.loads(Path(args.dataset).read_text(encoding="utf8")),
        "boundary": "end of last Silero speech segment, padding disabled; outbound audio payload received by loopback WebSocket client",
        "free_bytes": disk_guard(),
    }


async def trial(
    url: str,
    path: Path,
    timeout: float,
    audio_dir: Path,
    trial_id: str,
    start_barrier: asyncio.Barrier | None = None,
) -> dict:
    samples, rate = sf.read(path, dtype="float32")
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    samples16 = resample_poly(samples, 16000, rate).astype(np.float32)
    segments = get_speech_timestamps(
        samples16, VadOptions(speech_pad_ms=0, min_silence_duration_ms=500)
    )
    if not segments:
        return {"status": "no_reference_speech", "clip": path.name}
    speech_end_sample = int(segments[-1]["end"])
    samples8 = resample_poly(samples16, 1, 2)
    pcm = (np.clip(samples8, -1, 1) * 32767).astype(np.int16)
    pcm = np.concatenate([pcm, np.zeros(8000 * 4, dtype=np.int16)])
    row = {
        "trial_id": trial_id,
        "clip": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "speech_end_sample_16khz": speech_end_sample,
        "vad_options": {"speech_pad_ms": 0},
        "status": "timeout",
        "messages": [],
        "events": [],
        "trace_ids": [],
    }
    received = []
    first = asyncio.Event()
    done = asyncio.Event()
    completed_trace_ids: set[str] = set()
    trace_id = None
    if start_barrier is not None:
        await start_barrier.wait()
    async with websockets.connect(
        url.replace("http", "ws") + "/websocket/offer", max_size=32 * 1024**2
    ) as ws:
        await ws.send(json.dumps({"event": "start", "websocket_id": str(uuid4())}))
        start_ns = time.perf_counter_ns()
        row["send_start_ns"] = start_ns
        row["speech_end_ns"] = start_ns + int(speech_end_sample / 16000 * 1e9)
        row["scheduled_speech_end_ns"] = row["speech_end_ns"]
        row["input_packet_times"] = []

        async def send_audio():
            for offset in range(0, len(pcm), 160):
                deadline = start_ns / 1e9 + offset / 8000
                await asyncio.sleep(max(0, deadline - time.perf_counter()))
                packet = audioop.lin2ulaw(pcm[offset : offset + 160].tobytes(), 2)
                emitted_ns = time.perf_counter_ns()
                row["input_packet_times"].append(
                    {"sample_offset_8khz": offset, "emitted_ns": emitted_ns}
                )
                end_offset = speech_end_sample / 2 - offset
                if 0 <= end_offset < 160:
                    row["speech_end_ns"] = emitted_ns + int(end_offset / 8000 * 1e9)
                await ws.send(
                    json.dumps(
                        {"event": "media", "media": {"payload": base64.b64encode(packet).decode()}}
                    )
                )

        async def receive_audio():
            nonlocal trace_id
            async for raw in ws:
                message = json.loads(raw)
                if message.get("type") == "vaak_trace":
                    trace_id = message["trace_id"]
                    row["trace_ids"].append(trace_id)
                elif message.get("type") == "vaak_turn_end":
                    completed_trace_ids.add(message["trace_id"])
                    if first.is_set() and row.get("trace_id") == message["trace_id"]:
                        done.set()
                elif message.get("event") == "media":
                    now = time.perf_counter_ns()
                    packet = base64.b64decode(message["media"]["payload"])
                    if packet:
                        received.append(audioop.ulaw2lin(packet, 2))
                        if not first.is_set():
                            row["trace_id"] = message.get("trace_id", trace_id)
                            row["trace_binding"] = (
                                "audio_payload" if "trace_id" in message else "input_notice"
                            )
                            if row["trace_id"] in completed_trace_ids:
                                done.set()
                            row["first_audio_received_ns"] = now
                            row["response_ms"] = (now - row["speech_end_ns"]) / 1e6
                            row["status"] = "audio_received"
                            first.set()
                else:
                    if message.get("type") == "log" and message.get("data") == "pause_detected":
                        row.setdefault("endpoint_notice_ns", time.perf_counter_ns())
                    row["messages"].append(message)

        sender = asyncio.create_task(send_audio())
        receiver = asyncio.create_task(receive_audio())
        try:
            await asyncio.wait_for(first.wait(), timeout=timeout)
            await asyncio.wait_for(done.wait(), timeout=timeout)
            await asyncio.sleep(0.3)
        except TimeoutError:
            pass
        finally:
            sender.cancel()
            receiver.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)
            await ws.send(json.dumps({"event": "stop"}))
    if received:
        sf.write(
            audio_dir / (trial_id + ".wav"),
            np.frombuffer(b"".join(received), dtype=np.int16),
            24000,
        )
        row["output_nonzero_samples"] = int(
            np.count_nonzero(np.frombuffer(b"".join(received), dtype=np.int16))
        )
    async with httpx.AsyncClient(trust_env=False) as client:
        events = (await client.get(url + "/traces")).json()
    row["all_events"] = [event for event in events if event["trace_id"] in row["trace_ids"]]
    selected_trace = row.get("trace_id") or (row["trace_ids"][0] if row["trace_ids"] else None)
    row["events"] = [event for event in events if event["trace_id"] == selected_trace]
    if not any(e["event"] == "turn_completed" for e in row["events"]):
        row["status"] = "incomplete_turn" if received else "timeout"
    if (
        row.get("response_ms", 0) < 0
        or row.get("endpoint_notice_ns", row["speech_end_ns"]) < row["speech_end_ns"] - 20_000_000
    ):
        row["status"] = "premature_endpoint"
    if received and row["output_nonzero_samples"] == 0:
        row["status"] = "silent_output"
    if received and row.get("trace_binding") != "audio_payload":
        row["status"] = "unbound_audio_trace"
    timestamps = {event["event"]: event["monotonic_ns"] for event in row["events"]}
    pairs = {
        "endpoint_to_stt_ms": ("endpoint_decision", "stt_start"),
        "stt_ms": ("stt_start", "stt_final"),
        "context_ms": ("stt_final", "llm_start"),
        "llm_first_token_ms": ("llm_start", "llm_first_token"),
        "first_sentence_ms": ("llm_first_token", "tts_start"),
        "tts_first_chunk_ms": ("tts_start", "first_tts_chunk"),
        "outbound_handoff_ms": ("first_tts_chunk", "first_audio_byte_out"),
    }
    row["stages"] = {
        name: (timestamps[end] - timestamps[start]) / 1e6
        for name, (start, end) in pairs.items()
        if start in timestamps and end in timestamps
    }
    if row["status"] == "audio_received" and len(row["stages"]) == len(pairs):
        row["stages"]["endpointing_and_transport_ms"] = row["response_ms"] - sum(
            row["stages"].values()
        )
    elif row["status"] == "audio_received":
        row["status"] = "missing_trace_events"
    return row


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--clips", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    audio_dir = Path(args.audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    info = manifest(args)
    (output / "manifest.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8"
    )
    clips = [r for r in info["dataset"]["clips"] if r["split"] == "validation"][: args.clips]
    for repeat in range(-1, args.repeats):
        selected = clips[:1] if repeat == -1 else clips
        for clip in selected:
            disk_guard()
            trial_id = f"repeat{repeat}-" + clip["file"].removesuffix(".wav")
            try:
                row = await trial(
                    args.url,
                    Path(args.dataset).parent / clip["file"],
                    args.timeout,
                    audio_dir,
                    trial_id,
                )
            except Exception as exc:
                row = {
                    "trial_id": trial_id,
                    "clip": clip["file"],
                    "status": "error",
                    "error_type": type(exc).__name__,
                }
            row["repeat"] = repeat
            with (output / "turns.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            checkpoint("latency-benchmark", "after-heavy")
            print(trial_id, row["status"], row.get("response_ms"), flush=True)
    rows = [
        json.loads(line)
        for line in (output / "turns.jsonl").read_text(encoding="utf8").splitlines()
    ]
    measured = [r for r in rows if r["repeat"] >= 0]
    (output / "turns.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf8"
    )
    good = [r["response_ms"] for r in measured if r["status"] == "audio_received"]
    summary = {
        "attempted": len(measured),
        "successful": len(good),
        "failed": len(measured) - len(good),
        "p50_ms": float(np.percentile(good, 50)) if good else None,
        "p95_ms": float(np.percentile(good, 95)) if good else None,
        "min_ms": min(good) if good else None,
        "max_ms": max(good) if good else None,
        "outcomes": {
            status: sum(row["status"] == status for row in measured)
            for status in sorted({row["status"] for row in measured})
        },
    }
    stage_names = {name for row in measured for name in row.get("stages", {})}
    summary["stages"] = {}
    for name in sorted(stage_names):
        values = [
            row["stages"][name]
            for row in measured
            if row["status"] == "audio_received" and name in row.get("stages", {})
        ]
        if values:
            summary["stages"][name] = {
                "n": len(values),
                "p50_ms": float(np.percentile(values, 50)),
                "p95_ms": float(np.percentile(values, 95)),
            }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    with (output / "turns.csv").open("w", newline="", encoding="utf8") as stream:
        columns = [
            "commit",
            "trial_id",
            "clip",
            "repeat",
            "status",
            "response_ms",
            *sorted(stage_names),
        ]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            flat = {key: row.get(key) for key in columns if key != "commit"}
            flat["commit"] = info["commit"]
            flat.update(row.get("stages", {}))
            writer.writerow(flat)
    print(summary)


if __name__ == "__main__":
    checkpoint("latency-benchmark", "start")
    try:
        asyncio.run(main())
    finally:
        checkpoint("latency-benchmark", "end")
