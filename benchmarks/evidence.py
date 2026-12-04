"""Capture local experiment provenance without credentials or private prompts."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import httpx
import psutil


def server_configuration(url: str) -> dict:
    with httpx.Client(trust_env=False, timeout=10) as client:
        config = client.get(url + "/configuration").json()
        response = client.get(url + "/experiment-source")
        config["experiment_source"] = response.json() if response.status_code == 200 else None
    return config


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance(config: dict, *, ollama_url: str) -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    cache = Path(os.environ["HF_HOME"]) / "hub"
    references = {}
    for path in cache.glob("models--*/refs/*"):
        if path.is_file():
            references[str(path.relative_to(cache)).replace("\\", "/")] = path.read_text().strip()
    hardware = {
        "os": platform.platform(),
        "python": platform.python_version(),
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
    }
    with httpx.Client(base_url=ollama_url, trust_env=False, timeout=10) as client:
        ollama = {
            endpoint: client.get("/api/" + endpoint).json()
            for endpoint in ["version", "tags", "ps"]
        }
    return {
        "date": datetime.now(UTC).isoformat(),
        "commit": git("rev-parse", "HEAD"),
        "dirty": git("status", "--porcelain"),
        "configuration": config,
        "hardware": hardware,
        "versions": {
            name: version(name)
            for name in [
                "fastrtc",
                "faster-whisper",
                "ctranslate2",
                "kokoro-onnx",
                "onnxruntime",
                "ollama",
                "numpy",
                "psutil",
                "aiortc",
                "av",
                "scipy",
                "sounddevice",
                "websockets",
            ]
        },
        "model_revisions": references,
        "ollama": ollama,
    }
