"""Project cache bootstrap and boundary-based disk logging."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_revision() -> str | None:
    """Read Git locally or accept the host runner's recorded read-only bind revision."""
    supplied = os.environ.get("VAAK_BENCHMARK_COMMIT")
    if supplied:
        if len(supplied) != 40 or any(char not in "0123456789abcdef" for char in supplied):
            raise ValueError("Invalid benchmark source revision")
        return supplied
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def configure_runtime() -> dict[str, str]:
    if os.name != "nt":
        return {}
    settings: dict[str, str] = json.loads(
        Path(__file__).with_name("runtime_paths.json").read_text()
    )
    for name, value in settings.items():
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[name] = value
    sys.pycache_prefix = settings["PYTHONPYCACHEPREFIX"]
    tempfile.tempdir = settings["TEMP"]
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["NO_PROXY"] = "localhost,127.0.0.1"
    return settings


def folder_bytes(path: Path) -> tuple[int, int]:
    total = errors = 0
    try:
        if getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            return 0, 0
        for entry in os.scandir(path):
            try:
                info = entry.stat(follow_symlinks=False)
                if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                    continue
                if entry.is_dir(follow_symlinks=False):
                    size, failures = folder_bytes(Path(entry.path))
                    total += size
                    errors += failures
                elif entry.is_file(follow_symlinks=False):
                    total += info.st_size
            except OSError:
                errors += 1
    except OSError:
        errors += 1
    return total, errors


def checkpoint(step: str, boundary: str) -> dict:
    log = ROOT / "results/free-space.jsonl"
    previous = None
    if log.exists():
        with log.open(encoding="utf8") as stream:
            for line in stream:
                candidate = json.loads(line)
                if os.name != "nt" or "C" in candidate.get("free_bytes", {}):
                    previous = candidate
    drives = (
        {d: shutil.disk_usage(d + ":/").free for d in ("C", "D")}
        if os.name == "nt"
        else {"workspace": shutil.disk_usage(ROOT).free}
    )
    profile = Path.home()
    folders = {}
    failures = {}
    tracked = (
        (
            ".cache",
            ".codex",
            ".ollama",
            "AppData/Local/Temp",
            "AppData/Local/uv/cache",
            "AppData/Local/pip/Cache",
            "AppData/Local/npm-cache",
            "AppData/Local/Docker",
        )
        if os.name == "nt"
        else ()
    )
    for relative in tracked:
        path = profile / relative
        size, errors = folder_bytes(path)
        folders[str(path)] = size
        failures[str(path)] = errors
    growth = []
    c_low = drives.get("C", 8_000_000_000) < 8_000_000_000
    if c_low and previous:
        for name, size in folders.items():
            delta = size - previous["folder_bytes"].get(name, size)
            if delta > 0:
                growth.append({"path": name, "growth_bytes": delta})
        growth.sort(key=lambda row: row["growth_bytes"], reverse=True)
    record = {
        "date": datetime.now(UTC).isoformat(),
        "step": step,
        "boundary": boundary,
        "commit": source_revision(),
        "free_bytes": drives,
        "folder_bytes": folders,
        "scan_errors": failures,
        "C_below_8GB": c_low,
        "growing_C_folders": growth,
        "method": "logical lengths, reparse points skipped; growth relative to previous boundary",
    }
    log.parent.mkdir(exist_ok=True)
    with log.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(record) + "\n")
    print(
        f"{step} {boundary}: "
        + ", ".join(f"{drive}: {free:,} bytes free" for drive, free in drives.items()),
        flush=True,
    )
    if record["C_below_8GB"]:
        print("C: below 8 GB. Measured growing folders:", json.dumps(growth), flush=True)
    if (
        drives.get("C", 5_000_000_000) < 5_000_000_000
        or drives.get("D", drives.get("workspace", 10_000_000_000)) < 10_000_000_000
    ):
        raise RuntimeError("Disk guard reached")
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step")
    parser.add_argument("boundary", choices=["start", "end", "before-heavy", "after-heavy"])
    args = parser.parse_args()
    checkpoint(args.step, args.boundary)


if __name__ == "__main__":
    main()
