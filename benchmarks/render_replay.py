# ruff: noqa: E402
"""Render captured input/output waveforms with a measured response timestamp."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

from benchmarks.evidence import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--trial-id")
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.provenance.exists():
        raise FileExistsError("Choose new output and provenance filenames")
    source = args.run / "turns.jsonl"
    rows = [json.loads(line) for line in source.read_text(encoding="utf8").splitlines()]
    row = next(
        row
        for row in rows
        if row["status"] == "audio_received"
        and not row.get("warmup", False)
        and row.get("repeat", -1) >= 0
        and (args.trial_id is None or row["trial_id"] == args.trial_id)
    )
    clip = row["clip"]["file"] if isinstance(row["clip"], dict) else row["clip"]
    input_path = args.dataset_dir / clip
    output_path = args.audio_dir / (row["trial_id"] + ".wav")
    input_audio, input_rate = sf.read(input_path)
    output_audio, output_rate = sf.read(output_path)
    if input_audio.ndim == 2:
        input_audio = input_audio.mean(axis=1)
    if output_audio.ndim == 2:
        output_audio = output_audio.mean(axis=1)
    response_start = row["speech_end_sample_16khz"] / 16000 + row["response_ms"] / 1000
    total = max(len(input_audio) / input_rate, response_start + len(output_audio) / output_rate)
    width, height, fps, limit = 800, 360, 8, 10_000_000
    font_path = args.font or Path("C:/Windows/Fonts/arial.ttf")

    def font(size):
        return (
            ImageFont.truetype(str(font_path), size)
            if font_path.exists()
            else ImageFont.load_default(size=size)
        )

    normal, small, title = font(18), font(14), font(25)
    frames = []

    def wave(draw, audio, rate, start, y):
        seconds = len(audio) / rate
        left, right = 40 + start / total * 720, 40 + (start + seconds) / total * 720
        pieces = np.array_split(audio, max(2, int(right - left)))
        peaks = np.array([np.max(np.abs(piece)) if len(piece) else 0 for piece in pieces])
        scale = max(float(np.max(peaks)), 1e-9)
        for index, peak in enumerate(peaks):
            x, amplitude = left + index, float(peak) / scale * 31
            draw.line((x, y - amplitude, x, y + amplitude), fill=(173, 194, 202))

    for index in range(math.ceil(total * fps) + 1):
        moment = index / fps
        image = Image.new("RGB", (width, height), (19, 24, 28))
        draw = ImageDraw.Draw(image)
        draw.text((32, 22), "vaak - recorded speech replay", font=title, fill=(237, 241, 243))
        draw.text(
            (32, 63),
            "Captured input and agent audio - loopback WebSocket",
            font=small,
            fill=(173, 194, 202),
        )
        draw.text((32, 105), "User speech", font=normal, fill=(237, 241, 243))
        wave(draw, input_audio, input_rate, 0, 164)
        draw.text((32, 213), "Agent reply", font=normal, fill=(237, 241, 243))
        wave(draw, output_audio, output_rate, response_start, 272)
        cursor = 40 + min(moment, total) / total * 720
        draw.line((cursor, 137, cursor, 305), fill=(81, 198, 171), width=2)
        draw.text(
            (32, 321),
            f"First payload {row['response_ms'] / 1000:.2f} s after detected speech end",
            font=small,
            fill=(237, 241, 243),
        )
        draw.text((555, 321), "Google FLEURS / CC BY 4.0", font=small, fill=(173, 194, 202))
        frames.append(image.quantize(colors=64))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=1000 // fps,
        loop=0,
        optimize=True,
    )
    manifest = {
        "date": datetime.now(UTC).isoformat(),
        "render_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_result": str(source),
        "source_sha256": sha256(source),
        "source_sha256_scope": "local capture file bytes, before any Git line-ending normalization",
        "source_json_content_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode(
                "utf8"
            )
        ).hexdigest(),
        "source_json_content_encoding": "UTF-8 JSON array of parsed rows; sorted keys, ensure_ascii=False, separators=(',', ':'); no trailing newline",
        "trial_id": row["trial_id"],
        "source_manifest": json.loads((args.run / "manifest.json").read_text(encoding="utf8")),
        "input_sha256": sha256(input_path),
        "output_audio_sha256": sha256(output_path),
        "render_configuration": {
            "width": width,
            "height": height,
            "fps": fps,
            "font": str(font_path),
            "size_limit_bytes": limit,
        },
        "size_bytes": args.output.stat().st_size,
        "frames": len(frames),
        "gif_sha256": sha256(args.output),
        "versions": {package: version(package) for package in ["pillow", "numpy", "soundfile"]},
        "render_hardware": {"os": platform.platform(), "cpu": platform.processor()},
        "caption": "Waveform replay of captured audio aligned to the recorded first-payload delay; no microphone or screen recording claim",
    }
    args.provenance.parent.mkdir(parents=True, exist_ok=True)
    with args.provenance.open("x", encoding="utf8") as stream:
        json.dump(manifest, stream, indent=2)
    print(
        json.dumps(
            {
                "bytes": manifest["size_bytes"],
                "frames": manifest["frames"],
                "provenance": str(args.provenance),
            }
        )
    )
    if manifest["size_bytes"] > limit:
        raise RuntimeError("Demo exceeds declared size budget")


if __name__ == "__main__":
    checkpoint("G-replay-render", "before-heavy")
    try:
        main()
    finally:
        checkpoint("G-replay-render", "after-heavy")
