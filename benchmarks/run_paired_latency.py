# ruff: noqa: E402
"""Counterbalanced one-variable latency experiment on development/held-out clips."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import numpy as np

from benchmarks.evidence import provenance, server_configuration, sha256
from benchmarks.resources import ResourceSampler, summarize_resources
from benchmarks.run_latency import trial


def differences(left, right, prefix=""):
    result = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) | set(right)):
            result.extend(differences(left.get(key), right.get(key), prefix + "/" + key))
    elif left != right:
        result.append({"field": prefix, "baseline": left, "candidate": right})
    return result


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="http://127.0.0.1:7860/baseline")
    parser.add_argument("--candidate", default="http://127.0.0.1:7860/loopback")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--clips", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--warmup-audio")
    args = parser.parse_args()
    if args.split == "test" and not args.warmup_audio:
        raise ValueError("Held-out runs require separate development audio for warm-up")
    output, audio = Path(args.output), Path(args.audio_dir)
    output.mkdir(parents=True, exist_ok=False)
    audio.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf8"))
    clips = [clip for clip in dataset["clips"] if clip["split"] == args.split][: args.clips]
    configurations = {
        name: server_configuration(url)
        for name, url in [("baseline", args.baseline), ("candidate", args.candidate)]
    }
    changes = differences(configurations["baseline"], configurations["candidate"])
    if [change["field"] for change in changes] != ["/llm/ollama_host"]:
        raise RuntimeError("The comparison requires exactly one configured change")
    info = provenance(vars(args), ollama_url=args.ollama_url)
    info.update(dataset=dataset, agent_configurations=configurations, changes=changes)
    info["protocol"] = {
        "bottleneck": "LLM first token is the largest measured first-release stage",
        "hypothesis": "explicit IPv4 loopback avoids a native Windows connection delay while reaching the identical local model server",
        "primary": "mean paired reduction in speech-end-to-first-received-audio milliseconds, with independent-clip bootstrap interval",
        "schedule": "each clip and repeat paired; AB/BA order alternates; one warm-up per arm excluded; one active turn at a time; shared STT/TTS model objects",
        "retention": "at least three independent paired-success clips; positive lower endpoint of paired clip-bootstrap 95% interval; no successful baseline turn becomes a candidate failure; no increase in total failures; byte-identical output WAVs for every paired success. Common failures remain in all denominators and are noncomparable latency pairs. Otherwise reject or mark inconclusive and keep the original default",
        "separation": "development uses validation clips; held-out run uses later test rows never used in language evaluation or tuning; freeze configuration after development",
        "quality_guard": "byte-identical complete received speech output across arms; this verifies unchanged output and does not assess factual response quality",
    }
    (output / "manifest.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8"
    )
    rows, pairs = [], []
    with ResourceSampler(output / "resources.jsonl", pid=args.server_pid):
        warmup_path = (
            Path(args.warmup_audio)
            if args.warmup_audio
            else Path(args.dataset).parent / clips[0]["file"]
        )
        for arm, url in [("baseline", args.baseline), ("candidate", args.candidate)]:
            row = await trial(url, warmup_path, 60, audio, "warmup-" + arm)
            row.update(arm=arm, warmup=True)
            rows.append(row)
            with (output / "turns.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row) + "\n")
        for repeat in range(args.repeats):
            for index, clip in enumerate(clips):
                pair = {}
                order = (
                    ["baseline", "candidate"]
                    if (repeat + index) % 2 == 0
                    else ["candidate", "baseline"]
                )
                for arm in order:
                    checkpoint("F-" + args.split + "-" + arm, "before-heavy")
                    name = f"repeat{repeat}-clip{index}-{arm}"
                    try:
                        row = await trial(
                            getattr(args, arm),
                            Path(args.dataset).parent / clip["file"],
                            60,
                            audio,
                            name,
                        )
                    except Exception as exc:
                        row = {
                            "trial_id": name,
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    row.update(arm=arm, warmup=False, repeat=repeat, clip=clip, order=order)
                    if (audio / (name + ".wav")).exists():
                        row["output_sha256"] = sha256(audio / (name + ".wav"))
                    pair[arm] = row
                    rows.append(row)
                    with (output / "turns.jsonl").open("a", encoding="utf8") as stream:
                        stream.write(json.dumps(row) + "\n")
                    checkpoint("F-" + args.split + "-" + arm, "after-heavy")
                    print(name, row["status"], row.get("response_ms"), flush=True)
                valid = all(pair[arm]["status"] == "audio_received" for arm in pair)
                pairs.append(
                    {
                        "clip": clip["file"],
                        "repeat": repeat,
                        "valid": valid,
                        "baseline_status": pair["baseline"]["status"],
                        "candidate_status": pair["candidate"]["status"],
                        "regressed_outcome": pair["baseline"]["status"] == "audio_received"
                        and pair["candidate"]["status"] != "audio_received",
                        "reduction_ms": pair["baseline"]["response_ms"]
                        - pair["candidate"]["response_ms"]
                        if valid
                        else None,
                        "same_output": pair["baseline"].get("output_sha256")
                        == pair["candidate"].get("output_sha256")
                        if valid
                        else None,
                    }
                )
    (output / "turns.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf8"
    )
    stages = sorted({name for row in rows for name in row.get("stages", {})})
    with (output / "turns.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "commit",
                "trial_id",
                "clip",
                "arm",
                "warmup",
                "repeat",
                "status",
                "response_ms",
                *stages,
            ],
        )
        writer.writeheader()
        for row in rows:
            clip = row["clip"]["file"] if isinstance(row.get("clip"), dict) else row.get("clip")
            writer.writerow(
                {
                    "commit": info["commit"],
                    "trial_id": row["trial_id"],
                    "clip": clip,
                    "arm": row["arm"],
                    "warmup": row["warmup"],
                    "repeat": row.get("repeat"),
                    "status": row["status"],
                    "response_ms": row.get("response_ms"),
                    **row.get("stages", {}),
                }
            )
    arms = {}
    for arm in ["baseline", "candidate"]:
        selected = [row for row in rows if row["arm"] == arm and not row["warmup"]]
        valid = [row["response_ms"] for row in selected if row["status"] == "audio_received"]
        ttft = [
            row["stages"]["llm_first_token_ms"]
            for row in selected
            if row["status"] == "audio_received"
        ]
        arms[arm] = {
            "attempted": len(selected),
            "completed": len(valid),
            "failed": len(selected) - len(valid),
            "p50_ms": float(np.percentile(valid, 50)) if valid else None,
            "p95_ms": float(np.percentile(valid, 95)) if valid else None,
            "min_ms": min(valid) if valid else None,
            "max_ms": max(valid) if valid else None,
            "llm_first_token_p50_ms": float(np.percentile(ttft, 50)) if ttft else None,
        }
        stage_names = {name for row in selected for name in row.get("stages", {})}
        arms[arm]["stages"] = {}
        for name in sorted(stage_names):
            values = [
                row["stages"][name]
                for row in selected
                if row["status"] == "audio_received" and name in row.get("stages", {})
            ]
            if values:
                arms[arm]["stages"][name] = {
                    "n": len(values),
                    "p50_ms": float(np.percentile(values, 50)),
                    "p95_ms": float(np.percentile(values, 95)),
                    "min_ms": min(values),
                    "max_ms": max(values),
                }
    clip_gains = [
        float(
            np.mean(
                [
                    row["reduction_ms"]
                    for row in pairs
                    if row["clip"] == clip["file"] and row["valid"]
                ]
            )
        )
        for clip in clips
        if any(row["valid"] and row["clip"] == clip["file"] for row in pairs)
    ]
    interval = None
    if clip_gains:
        gains = np.asarray(clip_gains)
        rng = np.random.default_rng(4412)
        means = gains[rng.integers(0, len(gains), size=(2000, len(gains)))].mean(axis=1)
        interval = [float(v) for v in np.percentile(means, [2.5, 97.5])]
    retained = bool(
        interval
        and len(clip_gains) >= 3
        and interval[0] > 0
        and arms["candidate"]["failed"] <= arms["baseline"]["failed"]
        and not any(pair["regressed_outcome"] for pair in pairs)
        and all(pair["same_output"] for pair in pairs if pair["valid"])
    )
    summary = {
        "arms": arms,
        "pairs": pairs,
        "independent_clips": len(clip_gains),
        "mean_paired_reduction_ms": float(np.mean(clip_gains)) if clip_gains else None,
        "clip_bootstrap_95_interval_ms": interval,
        "bootstrap_draws": 2000,
        "bootstrap_seed": 4412,
        "comparable_pairs": sum(pair["valid"] for pair in pairs),
        "noncomparable_pairs": sum(not pair["valid"] for pair in pairs),
        "all_comparable_outputs_identical": all(
            pair["same_output"] for pair in pairs if pair["valid"]
        ),
        "retain_candidate": retained,
        "resources": summarize_resources(output / "resources.jsonl"),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    checkpoint("F-paired-latency", "start")
    try:
        asyncio.run(main())
    finally:
        checkpoint("F-paired-latency", "end")
