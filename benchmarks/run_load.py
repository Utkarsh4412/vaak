# ruff: noqa: E402
"""Synchronized real-audio session sweep against a prospectively saved target."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import numpy as np

from benchmarks.evidence import provenance, server_configuration
from benchmarks.resources import ResourceSampler, summarize_resources
from benchmarks.run_latency import trial


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--dataset", default="docs/runtime/datasets/fleurs/en_us.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--target-ms", type=float, default=6000)
    parser.add_argument("--loads", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stop-after-target-miss", action="store_true")
    args = parser.parse_args()
    if args.loads != list(range(1, max(args.loads) + 1)):
        raise ValueError("Capacity requires a contiguous ascending sweep starting at one")
    output, audio_dir = Path(args.output), Path(args.audio_dir)
    output.mkdir(parents=True, exist_ok=False)
    audio_dir.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf8"))
    clips = [clip for clip in dataset["clips"] if clip["split"] == "validation"][:3]
    info = provenance(vars(args), ollama_url=args.ollama_url)
    info["dataset"] = dataset
    info["agent_configuration"] = server_configuration(args.url)
    info["protocol"] = {
        "target_ms": args.target_ms,
        "target_basis": "declared before load observations, rounded engineering target above the first-release native development p95",
        "warmup": "one real turn before sweep, excluded",
        "workload": "three distinct development clips, one per repeat, same clip sent concurrently within each group; fresh session history; barrier before socket connects; actual send skew saved",
        "qualification": "every requested client completed valid speech and measured p95 <= target; report errors and rejections separately; capacity is the largest continuous qualifying prefix of tested loads",
        "boundary": "detector-derived speech end to first received loopback WebSocket audio payload",
        "stopping": "stop at first target miss"
        if args.stop_after_target_miss
        else "test all declared loads",
    }
    (output / "manifest.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8"
    )
    rows, summaries = [], []
    with ResourceSampler(output / "resources.jsonl", pid=args.server_pid) as sampler:
        warmup = await trial(
            args.url, Path(args.dataset).parent / clips[0]["file"], 45, audio_dir, "warmup"
        )
        (output / "warmup.json").write_text(json.dumps(warmup, indent=2))
        for load in args.loads:
            sampler.phase = "load" + str(load)
            checkpoint("E-load-" + str(load), "before-heavy")
            group_rows = []
            for repeat in range(args.repeats):
                checkpoint(f"E-load-{load}-repeat-{repeat}", "before-heavy")
                barrier = asyncio.Barrier(load)
                clip = clips[repeat % len(clips)]

                async def client(index, *, load=load, repeat=repeat, clip=clip, barrier=barrier):
                    name = f"load{load}-repeat{repeat}-client{index}"
                    try:
                        row = await asyncio.wait_for(
                            trial(
                                args.url,
                                Path(args.dataset).parent / clip["file"],
                                45,
                                audio_dir,
                                name,
                                barrier,
                            ),
                            timeout=110,
                        )
                    except Exception as exc:
                        row = {
                            "trial_id": name,
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    return row | {"load": load, "repeat": repeat, "client": index}

                measured = await asyncio.gather(*(client(index) for index in range(load)))
                starts = [row["send_start_ns"] for row in measured if "send_start_ns" in row]
                skew = (max(starts) - min(starts)) / 1e6 if starts else None
                for row in measured:
                    row["group_send_skew_ms"] = skew
                    with (output / "turns.jsonl").open("a", encoding="utf8") as stream:
                        stream.write(json.dumps(row) + "\n")
                rows.extend(measured)
                group_rows.extend(measured)
                checkpoint("E-load-" + str(load), "after-heavy")
            good = [row["response_ms"] for row in group_rows if row["status"] == "audio_received"]
            p95 = float(np.percentile(good, 95)) if good else None
            summaries.append(
                {
                    "load": load,
                    "requested": len(group_rows),
                    "completed": len(good),
                    "p50_ms": float(np.percentile(good, 50)) if good else None,
                    "p95_ms": p95,
                    "min_ms": min(good) if good else None,
                    "max_ms": max(good) if good else None,
                    "outcomes": {
                        status: sum(row["status"] == status for row in group_rows)
                        for status in {row["status"] for row in group_rows}
                    },
                    "qualified": len(good) == len(group_rows)
                    and p95 is not None
                    and p95 <= args.target_ms,
                    "resources": summarize_resources(
                        output / "resources.jsonl", "load" + str(load)
                    ),
                }
            )
            print(json.dumps(summaries[-1]), flush=True)
            (output / "summary-checkpoint.json").write_text(json.dumps(summaries, indent=2))
            if args.stop_after_target_miss and not summaries[-1]["qualified"]:
                break
    capacity = 0
    for row in summaries:
        if not row["qualified"]:
            break
        capacity = row["load"]
    summary = {
        "target_ms": args.target_ms,
        "capacity": capacity,
        "declared_loads": args.loads,
        "tested_loads": [row["load"] for row in summaries],
        "stopped_after_target_miss": args.stop_after_target_miss
        and not summaries[-1]["qualified"],
        "loads": summaries,
        "resources": summarize_resources(output / "resources.jsonl"),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    checkpoint("E-load", "start")
    try:
        asyncio.run(main())
    finally:
        checkpoint("E-load", "end")
