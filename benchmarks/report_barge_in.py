# ruff: noqa: E402
"""Interpret finite playout observations without treating censoring as a stop."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import numpy as np


def observation(row: dict) -> dict:
    start = row.get("interrupt_speech_onset_ns")
    end = row.get("observation_end_ns")
    if row["status"] != "observed" or start is None or end is None:
        return {
            "status": row["status"],
            "observed_stop_ms": None,
            "right_censored": False,
            "underflows": row.get("playout_underflows", 0),
        }
    callbacks = [
        frame
        for frame in row["device_callbacks"]
        if frame["dac_start_ns"] + int(frame["frames"] / 48000 * 1e9) <= end
    ]
    active = [
        frame["dac_start_ns"] + int(frame["active_last"] / 48000 * 1e9)
        for frame in callbacks
        if frame["active_last"] is not None
    ]
    if not active:
        return {
            "status": "no_activity",
            "observed_stop_ms": None,
            "right_censored": False,
            "underflows": row.get("playout_underflows", 0),
        }
    last = max(active)
    tail = (end - last) / 1e6
    censored = tail < 300
    return {
        "status": "observed",
        "last_observed_activity_ms": (last - start) / 1e6,
        "observed_stop_ms": (last - start) / 1e6 if not censored else None,
        "right_censored": censored,
        "silent_tail_ms": tail,
        "underflows": row.get("playout_underflows", 0),
    }


def report(rows: list[dict], target_ms: float) -> dict:
    pairs = []
    for repeat in sorted({row["repeat"] for row in rows}):
        controls = [row for row in rows if row["repeat"] == repeat and not row["interrupted"]]
        interrupts = [row for row in rows if row["repeat"] == repeat and row["interrupted"]]
        control = (
            observation(controls[0])
            if controls
            else {"status": "missing", "observed_stop_ms": None}
        )
        interrupt = (
            observation(interrupts[0])
            if interrupts
            else {"status": "missing", "observed_stop_ms": None}
        )
        stop = interrupt.get("observed_stop_ms")
        control_lower = control.get("last_observed_activity_ms")
        gain_lower = (
            control_lower - stop if control_lower is not None and stop is not None else None
        )
        valid = (
            control["status"] == "observed"
            and interrupt["status"] == "observed"
            and stop is not None
            and stop >= 0
            and gain_lower is not None
            and gain_lower >= 300
            and not control.get("underflows")
            and not interrupt.get("underflows")
        )
        pairs.append(
            {
                "repeat": repeat,
                "control": control,
                "interrupt": interrupt,
                "earlier_than_control_lower_bound_ms": gain_lower,
                "qualified_cancellation": valid,
                "meets_target": valid and stop <= target_ms,
            }
        )
    values = [
        pair["interrupt"]["observed_stop_ms"] for pair in pairs if pair["qualified_cancellation"]
    ]
    return {
        "attempted_pairs": len(pairs),
        "qualified_cancellations": len(values),
        "target_stop_ms": target_ms,
        "target_met_pairs": sum(pair["meets_target"] for pair in pairs),
        "right_censored_interrupts": sum(
            pair["interrupt"].get("right_censored", False) for pair in pairs
        ),
        "error_or_missing_pairs": sum(
            pair["control"]["status"] != "observed" or pair["interrupt"]["status"] != "observed"
            for pair in pairs
        ),
        "underflow_pairs": sum(
            bool(pair["control"].get("underflows") or pair["interrupt"].get("underflows"))
            for pair in pairs
        ),
        "pairs": pairs,
        "p50_ms": float(np.percentile(values, 50)) if values else None,
        "p95_ms": float(np.percentile(values, 95)) if values else None,
        "min_ms": min(values) if values else None,
        "max_ms": max(values) if values else None,
        "statistic_scope": "qualified matched cancellations only, all errors/censoring separately counted; one development interrupt clip repeated; PortAudio DAC timestamp boundary, no acoustic microphone loopback",
        "censoring": "last active sample is a lower bound when no >=300 ms silent tail is observed; never report observation-window end as actual stop",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    source = args.run / "trials.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    manifest = json.loads((args.run / "manifest.json").read_text())
    result = report(rows, manifest["protocol"]["target_stop_ms"])
    result.update(
        analysis_date=datetime.now(UTC).isoformat(),
        analysis_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source=str(source),
    )
    with (args.run / "censoring-report.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    checkpoint("E-playout-report", "start")
    try:
        main()
    finally:
        checkpoint("E-playout-report", "end")
