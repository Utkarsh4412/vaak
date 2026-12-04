# ruff: noqa: E402
"""Measure fresh local HTTP connections without invoking a language model."""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import httpx

from benchmarks.evidence import provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    info = provenance(
        {
            "protocol": "fresh HTTP client for each local version request; alternating order; three repeats; no inference",
            "urls": ["http://localhost:11434", "http://127.0.0.1:11434"],
        },
        ollama_url="http://127.0.0.1:11434",
    )
    info["localhost_resolution"] = [
        {"family": int(family), "type": int(kind), "protocol": protocol, "address": address}
        for family, kind, protocol, _, address in socket.getaddrinfo(
            "localhost", 11434, type=socket.SOCK_STREAM
        )
    ]
    (args.output / "manifest.json").write_text(json.dumps(info, indent=2))
    for repeat in range(3):
        hosts = ["localhost", "127.0.0.1"] if repeat % 2 == 0 else ["127.0.0.1", "localhost"]
        for host in hosts:
            events = []

            def trace(event, details, events=events):
                events.append({"event": event, "monotonic_ns": time.perf_counter_ns()})

            start = time.perf_counter_ns()
            row = {"repeat": repeat, "host": host, "events": events}
            try:
                with httpx.Client(trust_env=False, timeout=10) as client:
                    response = client.request(
                        "GET", "http://" + host + ":11434/api/version", extensions={"trace": trace}
                    )
                row.update(status_code=response.status_code, body=response.json())
            except Exception as exc:
                row.update(error_type=type(exc).__name__, error=str(exc))
            row["request_ms"] = (time.perf_counter_ns() - start) / 1e6
            timestamps = {event["event"]: event["monotonic_ns"] for event in events}
            if (
                "connection.connect_tcp.started" in timestamps
                and "connection.connect_tcp.complete" in timestamps
            ):
                row["connect_ms"] = (
                    timestamps["connection.connect_tcp.complete"]
                    - timestamps["connection.connect_tcp.started"]
                ) / 1e6
            with (args.output / "requests.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(host, row.get("connect_ms"), row["request_ms"], flush=True)


if __name__ == "__main__":
    checkpoint("F-local-connection-probe", "before-heavy")
    try:
        main()
    finally:
        checkpoint("F-local-connection-probe", "after-heavy")
