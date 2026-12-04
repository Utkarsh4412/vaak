# ruff: noqa: E402
"""Recompute published aggregates and index the five engineering evidence questions."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import numpy as np

from benchmarks.evaluation import pooled, score
from benchmarks.report_barge_in import report as playout_report


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines()]


def close(actual, expected):
    return (
        actual is None
        and expected is None
        or actual is not None
        and expected is not None
        and abs(actual - expected) < 1e-6
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--arm", choices=["baseline", "candidate"], default="candidate")
    parser.add_argument("--languages", nargs="+", type=Path, required=True)
    parser.add_argument("--load", type=Path, required=True)
    parser.add_argument("--barge-in", type=Path, required=True)
    parser.add_argument("--offline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = []

    def check(name, condition, sources):
        checks.append(
            {"check": name, "passed": bool(condition), "sources": [str(path) for path in sources]}
        )

    latency = read(args.latency / "summary.json")
    latency_manifest = read(args.latency / "manifest.json")
    rows = lines(args.latency / "turns.jsonl")
    selected = [
        row
        for row in rows
        if not row.get("warmup", False)
        and row.get("repeat", -1) >= 0
        and row.get("arm", args.arm) == args.arm
    ]
    successful = [row["response_ms"] for row in selected if row["status"] == "audio_received"]
    summary = latency.get("arms", {}).get(args.arm, latency)
    count = summary.get("completed", summary.get("successful"))
    check(
        "latency denominators and percentiles recompute",
        count == len(successful)
        and summary["attempted"] == len(selected)
        and close(summary["p50_ms"], float(np.percentile(successful, 50)) if successful else None)
        and close(summary["p95_ms"], float(np.percentile(successful, 95)) if successful else None),
        [args.latency / "turns.jsonl", args.latency / "summary.json"],
    )
    languages, historical_language_runs = {}, []
    for directory in args.languages:
        report = read(directory / "report.json")
        raw = lines(directory / "clips.jsonl")
        historical_language_runs.append({"run": str(directory), "languages": report["languages"]})
        for row in raw:
            for mode in ["stt", "round_trip"]:
                recomputed = score(row["clip"]["reference"], row[mode]["text"])
                check(
                    "text edits " + row["clip"]["file"] + " " + mode,
                    row[mode]["wer"] == recomputed["wer"]
                    and row[mode]["cer"] == recomputed["cer"],
                    [directory / "clips.jsonl"],
                )
        for language, item in report["languages"].items():
            measured = [row for row in raw if row["language"] == language and not row["warmup"]]
            wer = pooled([row["stt"] for row in measured], "wer")
            tts = pooled([row["round_trip"] for row in measured], "wer")
            check(
                "pooled language denominators " + str(directory) + " " + language,
                wer == item["stt_wer"]
                and tts == item["tts_round_trip_wer"]
                and len(measured) == item["attempted"],
                [directory / "report.json", directory / "clips.jsonl"],
            )
            languages[language] = {"run": str(directory), "report": item}
    load = read(args.load / "summary.json")
    raw_load = lines(args.load / "turns.jsonl")
    prefix_capacity = 0
    prefix_open = True
    for item in load["loads"]:
        measured = [row for row in raw_load if row["load"] == item["load"]]
        values = [row["response_ms"] for row in measured if row["status"] == "audio_received"]
        p95 = float(np.percentile(values, 95)) if values else None
        qualified = len(values) == len(measured) and p95 is not None and p95 <= load["target_ms"]
        check(
            "load " + str(item["load"]) + " includes all requested clients",
            item["requested"] == len(measured)
            and item["completed"] == len(values)
            and close(item["p95_ms"], p95)
            and item["qualified"] == qualified,
            [args.load / "turns.jsonl", args.load / "summary.json"],
        )
        if prefix_open and qualified:
            prefix_capacity = item["load"]
        else:
            prefix_open = False
    check(
        "capacity follows continuous qualifying prefix",
        prefix_capacity == load["capacity"],
        [args.load / "summary.json"],
    )
    barge_manifest = read(args.barge_in / "manifest.json")
    barge = playout_report(
        lines(args.barge_in / "trials.jsonl"), barge_manifest["protocol"]["target_stop_ms"]
    )
    saved_barge = read(args.barge_in / "summary.json")
    check(
        "interruption report handles errors and right-censoring",
        all(barge[key] == saved_barge[key] for key in barge),
        [args.barge_in / "trials.jsonl", args.barge_in / "summary.json"],
    )
    offline = read(args.offline / "summary.json")
    commands = read(args.offline / "commands.json")
    blocked = any(
        "connect_ex" in row["stdout"]
        and row["exit_code"] == 0
        and not json.loads(row["stdout"])["connected"]
        for row in commands
        if "docker" in row["command"] and "exec" in row["command"]
    )
    check(
        "offline isolation and actual voice completion",
        blocked
        and offline["external_connection_blocked"]
        and offline["latency"]["successful"] == offline["latency"]["attempted"]
        and offline["latency"]["successful"] > 0,
        [
            args.offline / "commands.json",
            args.offline / "latency/turns.jsonl",
            args.offline / "summary.json",
        ],
    )
    check(
        "offline resource samples exist",
        offline["resources"]["samples"] > 0
        and offline["resources"]["peak_device_vram_mib"] is not None
        and offline["resources"]["peak_system_ram_used_bytes"] is not None,
        [args.offline / "resources.jsonl"],
    )
    result = {
        "date": datetime.now(UTC).isoformat(),
        "analysis_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "questions": [
            {
                "question": "How long from speech end to first received audio, and which stage dominates?",
                "answer": summary,
                "boundary": latency_manifest.get("protocol", latency_manifest.get("boundary")),
                "sources": [
                    str(args.latency / "manifest.json"),
                    str(args.latency / "turns.jsonl"),
                    str(args.latency / "summary.json"),
                ],
            },
            {
                "question": "Which languages work and what are the recognition and speech round-trip errors?",
                "answer": languages,
                "historical_runs_including_failures": historical_language_runs,
                "sources": [str(directory / "report.json") for directory in args.languages],
            },
            {
                "question": "How many sessions meet the prospective latency target, with what memory use?",
                "answer": load,
                "sources": [
                    str(args.load / "manifest.json"),
                    str(args.load / "turns.jsonl"),
                    str(args.load / "resources.jsonl"),
                ],
            },
            {
                "question": "How long does old audio keep playing after an interruption?",
                "answer": barge,
                "sources": [
                    str(args.barge_in / "manifest.json"),
                    str(args.barge_in / "trials.jsonl"),
                    str(args.barge_in / "summary.json"),
                ],
            },
            {
                "question": "Does an isolated full turn work offline on this laptop, within its memory budget?",
                "answer": offline,
                "sources": [
                    str(args.offline / "manifest.json"),
                    str(args.offline / "commands.json"),
                    str(args.offline / "resources.jsonl"),
                    str(args.offline / "latency/manifest.json"),
                ],
            },
        ],
        "checks": checks,
        "passed": all(item["passed"] for item in checks),
        "limitations": "Small public corpus; detector-derived speech boundaries; loopback latency and device-DAC interruption timing; shared recognizer in speech round trips; sampled host RAM/device VRAM include other applications; Hindi quality remains experimental.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(
        json.dumps({"passed": result["passed"], "checks": len(checks), "output": str(args.output)})
    )
    if not result["passed"]:
        raise RuntimeError("Evidence audit failed; see saved check results")


if __name__ == "__main__":
    checkpoint("G-evidence-audit", "start")
    try:
        main()
    finally:
        checkpoint("G-evidence-audit", "end")
