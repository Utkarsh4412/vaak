"""Finite resource sampling attached to a specific experiment, never a daemon."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil


class ResourceSampler:
    def __init__(self, path: Path, *, pid: int | None = None, period: float = 1):
        self.path, self.pid, self.period = path, pid, period
        self.stop = threading.Event()
        self.phase = "baseline"
        self.thread = threading.Thread(target=self.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=5)

    def run(self):
        with self.path.open("a", encoding="utf8") as stream:
            while not self.stop.is_set():
                start = time.perf_counter()
                memory = psutil.virtual_memory()
                row = {
                    "utc": datetime.now(UTC).isoformat(),
                    "monotonic_ns": time.perf_counter_ns(),
                    "system_ram_total_bytes": memory.total,
                    "system_ram_used_bytes": memory.total - memory.available,
                    "configured_period_seconds": self.period,
                    "errors": [],
                    "phase": self.phase,
                }
                if self.pid is not None:
                    try:
                        parent = psutil.Process(self.pid)
                        processes = [parent, *parent.children(recursive=True)]
                        row["app_processes"] = [
                            {"pid": process.pid, "rss_bytes": process.memory_info().rss}
                            for process in processes
                        ]
                        row["app_tree_rss_bytes"] = sum(
                            process["rss_bytes"] for process in row["app_processes"]
                        )
                    except psutil.Error as exc:
                        row["errors"].append(type(exc).__name__)
                try:
                    result = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=3,
                    )
                    if result.returncode:
                        raise RuntimeError("nvidia-smi failed")
                    row["gpu"] = [
                        {
                            "used_mib": int(parts[0]),
                            "total_mib": int(parts[1]),
                            "utilization_percent": int(parts[2]),
                        }
                        for parts in [
                            line.split(",") for line in result.stdout.strip().splitlines()
                        ]
                    ]
                except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    row["errors"].append(type(exc).__name__)
                row["sample_duration_seconds"] = time.perf_counter() - start
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                self.stop.wait(max(0, self.period - row["sample_duration_seconds"]))


def summarize_resources(path: Path, phase: str | None = None) -> dict:
    content = path.read_text()
    lines = content.splitlines()
    # During a running phase, only the final flushed newline is a checkpoint.
    if content and not content.endswith("\n"):
        lines = lines[:-1]
    rows = [json.loads(line) for line in lines]
    if phase is not None:
        rows = [row for row in rows if row.get("phase") == phase]
    rss = [row["app_tree_rss_bytes"] for row in rows if "app_tree_rss_bytes" in row]
    gpu = [device["used_mib"] for row in rows for device in row.get("gpu", [])]
    return {
        "samples": len(rows),
        "start": rows[0] if rows else None,
        "end": rows[-1] if rows else None,
        "peak_app_tree_rss_bytes": max(rss) if rss else None,
        "peak_system_ram_used_bytes": max(row["system_ram_used_bytes"] for row in rows)
        if rows
        else None,
        "peak_device_vram_mib": max(gpu) if gpu else None,
        "error_samples": sum(bool(row["errors"]) for row in rows),
        "scope": "app RSS sums may count shared pages twice; host RAM and device VRAM include other applications; discrete samples can miss brief peaks",
    }
