# ruff: noqa: E402
"""Fetch pinned public speech and transcripts into ignored D: storage."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from vaak.runtime import ROOT, checkpoint, configure_runtime

configure_runtime()

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REVISION = "168de341b3db6859a9bac1c50a2ef5e3b47647e0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--languages", nargs="+", default=["en_us"])
    parser.add_argument("--directory", default=str(ROOT / "docs/runtime/datasets/fleurs"))
    parser.add_argument("--development-count", type=int, default=5)
    parser.add_argument("--evaluation-count", type=int, default=10)
    parser.add_argument("--evaluation-offset", type=int, default=0)
    args = parser.parse_args()
    output = Path(args.directory)
    output.mkdir(parents=True, exist_ok=True)
    cache = output.parent / "hub"
    for language in args.languages:
        clips = []
        for split, count in [
            ("validation", args.development_count),
            ("test", args.evaluation_count),
        ]:
            if count == 0:
                continue
            checkpoint("fetch-" + language + "-" + split, "before-heavy")
            try:
                filename = f"{language}/{split}/0000.parquet"
                parquet = hf_hub_download(
                    "google/fleurs",
                    filename,
                    repo_type="dataset",
                    revision=REVISION,
                    cache_dir=str(cache),
                )
                offset = args.evaluation_offset if split == "test" else 0
                table = pq.read_table(parquet).slice(offset, count)
                for index, row in enumerate(table.to_pylist(), start=offset):
                    name = f"{language}-{split}-{index}.wav"
                    audio = row["audio"]["bytes"]
                    path = output / name
                    digest = hashlib.sha256(audio).hexdigest()
                    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                        raise RuntimeError("Existing audio differs from the pinned dataset")
                    if not path.exists():
                        path.write_bytes(audio)
                    clips.append(
                        {
                            "file": name,
                            "sha256": digest,
                            "id": row["id"],
                            "row_index": index,
                            "split": split,
                            "config": language,
                            "reference": row["transcription"],
                            "raw_reference": row["raw_transcription"],
                            "num_samples": row["num_samples"],
                            "gender": row["gender"],
                        }
                    )
            finally:
                checkpoint("fetch-" + language + "-" + split, "after-heavy")
        manifest = {
            "dataset": "google/fleurs",
            "revision": REVISION,
            "license": "CC-BY-4.0",
            "source": "https://huggingface.co/datasets/google/fleurs",
            "date": datetime.now(UTC).isoformat(),
            "selection": "dataset order; validation first rows for development; test rows from evaluation_offset held for evaluation",
            "evaluation_offset": args.evaluation_offset,
            "clips": clips,
        }
        (output / (language + ".json")).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8"
        )
        print(language, len(clips), "clips saved", flush=True)


if __name__ == "__main__":
    checkpoint("fetch-fleurs", "start")
    try:
        main()
    finally:
        checkpoint("fetch-fleurs", "end")
