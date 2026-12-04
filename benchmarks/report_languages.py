# ruff: noqa: E402
"""Add clip-level detection intervals and observed latency spread to raw results."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import numpy as np

from benchmarks.evaluation import binomial_interval, pooled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (args.run / "clips.jsonl").read_text(encoding="utf8").splitlines()
    ]
    result = {
        "analysis_date": datetime.now(UTC).isoformat(),
        "analysis_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_run": str(args.run),
        "languages": {},
    }
    for language in sorted({row["language"] for row in rows}):
        selected = [row for row in rows if row["language"] == language and not row["warmup"]]
        values = [
            row["buffer_to_first_pcm_ms"] for row in selected if row["status"] == "completed"
        ]
        result["languages"][language] = {
            "attempted": len(selected),
            "completed": len(values),
            "clips_with_errors": sum(bool(row["errors"]) for row in selected),
            "stt_wer": pooled([row["stt"] for row in selected], "wer"),
            "stt_cer": pooled([row["stt"] for row in selected], "cer"),
            "tts_round_trip_wer": pooled([row["round_trip"] for row in selected], "wer"),
            "tts_round_trip_cer": pooled([row["round_trip"] for row in selected], "cer"),
            "acoustic_language_id": binomial_interval(
                sum(row["auto"]["language"] == language for row in selected), len(selected)
            ),
            "reply_acoustic_language_id": binomial_interval(
                sum(
                    row.get("reply_acoustic_id", {}).get("language") == language
                    for row in selected
                ),
                len(selected),
            ),
            "buffer_to_first_pcm_ms": {
                "n": len(values),
                "p50": float(np.percentile(values, 50)) if values else None,
                "p95": float(np.percentile(values, 95)) if values else None,
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            },
        }
    with (args.run / "report.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    checkpoint("D-language-report", "start")
    try:
        main()
    finally:
        checkpoint("D-language-report", "end")
