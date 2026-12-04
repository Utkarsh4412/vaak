# ruff: noqa: E402
"""Finite silence/noise, disconnect and real service-failure probes."""

from __future__ import annotations

import argparse
import asyncio
import audioop
import base64
import json
import time
from pathlib import Path
from uuid import uuid4

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import httpx
import numpy as np
import soundfile as sf
import websockets
from scipy.signal import resample_poly

from benchmarks.evidence import provenance, server_configuration
from benchmarks.run_latency import trial


async def probe(url: str, samples: np.ndarray, *, disconnect_at_endpoint=False):
    messages, trace_ids = [], []
    row = {"status": "started", "disconnect_at_endpoint": disconnect_at_endpoint}
    async with websockets.connect(
        url.replace("http", "ws") + "/websocket/offer", max_size=32 * 1024**2
    ) as socket:
        await socket.send(json.dumps({"event": "start", "websocket_id": str(uuid4())}))
        start = time.perf_counter()
        row["send_start_ns"] = time.perf_counter_ns()

        async def sender():
            for offset in range(0, len(samples), 160):
                await asyncio.sleep(max(0, start + offset / 8000 - time.perf_counter()))
                packet = audioop.lin2ulaw(samples[offset : offset + 160].tobytes(), 2)
                await socket.send(
                    json.dumps(
                        {"event": "media", "media": {"payload": base64.b64encode(packet).decode()}}
                    )
                )
            await asyncio.sleep(3)

        async def receiver():
            async for message in socket:
                payload = json.loads(message)
                messages.append({"received_ns": time.perf_counter_ns(), "message": payload})
                if payload.get("type") == "vaak_trace":
                    trace_ids.append(payload["trace_id"])
                if (
                    disconnect_at_endpoint
                    and payload.get("type") == "log"
                    and payload.get("data") == "pause_detected"
                ):
                    return

        send, receive = asyncio.create_task(sender()), asyncio.create_task(receiver())
        try:
            if disconnect_at_endpoint:
                await asyncio.wait_for(receive, 30)
                row["endpoint_notice_received"] = True
            else:
                await asyncio.wait_for(send, 15)
            row["status"] = "observed"
        except TimeoutError:
            row["status"] = "timeout"
        finally:
            send.cancel()
            receive.cancel()
            await asyncio.gather(send, receive, return_exceptions=True)
            row["client_close_ns"] = time.perf_counter_ns()
    if disconnect_at_endpoint:
        # One bounded recovery allowance and one observation, no remote polling.
        await asyncio.sleep(15)
    async with httpx.AsyncClient(trust_env=False) as client:
        events = (await client.get(url + "/traces")).json()
        row["ready_after"] = (await client.get(url + "/ready")).status_code
    row["events"] = [event for event in events if event["trace_id"] in trace_ids]
    row["messages"] = messages
    row["audio_payloads"] = sum(message["message"].get("event") == "media" for message in messages)
    return row


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860/baseline")
    parser.add_argument("--fault-root", default="http://127.0.0.1:7860")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--clip", default="docs/runtime/datasets/fleurs/en_us-validation-0.wav")
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio-dir", required=True)
    args = parser.parse_args()
    output, audio = Path(args.output), Path(args.audio_dir)
    output.mkdir(parents=True, exist_ok=False)
    audio.mkdir(parents=True, exist_ok=True)
    info = provenance(vars(args), ollama_url=args.ollama_url)
    info["agent_configuration"] = server_configuration(args.url)
    info["protocol"] = {
        "seed": 4412,
        "silence_seconds": 3,
        "noise_seconds": 3,
        "noise_stddev_pcm16": 300,
        "noisy_speech_target_snr_db": 10,
        "faults": "unavailable arm connects to closed loopback port 9; missing-model arm requests an absent local model, no service or model is deleted",
        "expected": "silence/noise produce no reply, faults never qualify as completed successful turns and readiness returns 503, disconnection leaves healthy service and no completed reply on the abandoned session, recovery turn succeeds",
    }
    (output / "manifest.json").write_text(json.dumps(info, indent=2))
    rng = np.random.default_rng(4412)
    rows = []

    def save(row):
        with (output / "trials.jsonl").open("a", encoding="utf8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(row["test"], row["status"], row["passed"], flush=True)

    for name, pcm in [
        ("silence", np.zeros(24000, dtype=np.int16)),
        ("low_noise", rng.normal(0, 300, size=24000).astype(np.int16)),
    ]:
        checkpoint("E-robustness-" + name, "before-heavy")
        row = await probe(args.url, pcm)
        row.update(
            test=name,
            passed=row["status"] == "observed"
            and row["audio_payloads"] == 0
            and row["ready_after"] == 200,
        )
        rows.append(row)
        save(row)
        checkpoint("E-robustness-" + name, "after-heavy")
    values, rate = sf.read(args.clip, dtype="float32")
    wire = (resample_poly(values, 8000, rate) * 32767).astype(np.int16)
    checkpoint("E-disconnect", "before-heavy")
    row = await probe(
        args.url,
        np.concatenate([wire, np.zeros(32000, dtype=np.int16)]),
        disconnect_at_endpoint=True,
    )
    terminal = [
        event
        for event in row["events"]
        if event["event"] in {"turn_completed", "turn_failed_or_cancelled"}
    ]
    row.update(
        test="disconnect",
        terminal_events=terminal,
        passed=row["status"] == "observed"
        and row.get("endpoint_notice_received", False)
        and row["ready_after"] == 200
        and bool(terminal)
        and not any(event["event"] == "turn_completed" for event in terminal),
    )
    rows.append(row)
    save(row)
    checkpoint("E-disconnect", "after-heavy")
    noisy = values + rng.normal(0, np.sqrt(np.mean(values**2)) / np.sqrt(10), size=values.shape)
    noisy_path = audio / "noisy-development-input.wav"
    sf.write(noisy_path, noisy, rate)
    for name, url, path in [
        ("unavailable", args.fault_root + "/unavailable", Path(args.clip)),
        ("missing_model", args.fault_root + "/missing-model", Path(args.clip)),
        ("noisy_speech", args.url, noisy_path),
        ("recovery", args.url, Path(args.clip)),
    ]:
        checkpoint("E-robustness-" + name, "before-heavy")
        row = await trial(url, path, 20, audio, name)
        status = httpx.get(url + "/ready", trust_env=False).status_code
        expected_fault = name in {"unavailable", "missing_model"}
        row.update(
            test=name,
            ready=status,
            passed=(row["status"] != "audio_received" and status == 503)
            if expected_fault
            else row["status"] == "audio_received" and status == 200,
        )
        rows.append(row)
        save(row)
        checkpoint("E-robustness-" + name, "after-heavy")
    summary = {
        "attempted": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "outcomes": [
            {"test": row["test"], "passed": row["passed"], "status": row["status"]} for row in rows
        ],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    checkpoint("E-robustness", "start")
    try:
        asyncio.run(main())
    finally:
        checkpoint("E-robustness", "end")
