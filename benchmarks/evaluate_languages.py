# ruff: noqa: E402
"""Evaluate pinned public test clips with the actual local speech adapters."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import numpy as np
import soundfile as sf
from loguru import logger

from benchmarks.evaluation import pooled, score
from benchmarks.evidence import provenance, sha256
from vaak.config import AgentConfig
from vaak.llm.ollama import OllamaLLM
from vaak.pipeline import Pipeline
from vaak.session import Session
from vaak.stt.faster_whisper import FasterWhisperSTT
from vaak.tracing import STORE, TurnTrace
from vaak.tts.kokoro import KokoroTTS

LANGUAGES = {"en_us": "en", "hi_in": "hi", "fr_fr": "fr"}


def write(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="docs/runtime/datasets/fleurs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11435")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--languages", nargs="+", choices=list(LANGUAGES), default=list(LANGUAGES))
    args = parser.parse_args()
    languages = {name: LANGUAGES[name] for name in args.languages}
    output, audio_dir = Path(args.output), Path(args.audio_dir)
    output.mkdir(parents=True, exist_ok=False)
    audio_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(lambda message: print(message, end="", flush=True), level="WARNING")
    datasets = {
        name: json.loads((Path(args.dataset_dir) / (name + ".json")).read_text(encoding="utf8"))
        for name in languages
    }
    config = vars(args) | {
        "languages": languages,
        "stt": {
            "model": "small",
            "device": "cpu",
            "compute_type": "int8",
            "beam_size": 1,
            "vad_filter": True,
        },
        "llm": {"model": "llama3.2:1b", "max_tokens": 60, "temperature": 0, "top_p": 0.9},
        "normalization": "NFKC + casefold; remove Unicode punctuation/symbol/control; retain combining marks/digits; collapse whitespace; CER excludes spaces; no transliteration or number expansion",
        "split": "first test rows in pinned dataset order, no tuning on test clips",
        "failure_policy": "all clips retained; absent hypotheses score as deletions; missing language ID is incorrect; latency percentiles use completed nonempty turns with failures counted separately",
        "round_trip": "reference text -> Kokoro -> forced-language Faster-Whisper; recognizer reuse introduces correlated error and does not establish human intelligibility",
        "latency_boundary": "complete input buffer ready -> first nonempty pipeline PCM chunk; excludes live endpointing, transport and device playout",
        "language_detection": "Whisper acoustic detection without supplied/default language; router itself dispatches on configured session language",
    }
    manifest = provenance(config, ollama_url=args.ollama_url)
    manifest["datasets"] = datasets
    write(output / "manifest.json", manifest)
    checkpoint("D-model-initialization", "before-heavy")
    stt = FasterWhisperSTT()
    tts = KokoroTTS()
    llm = OllamaLLM(model="llama3.2:1b", ollama_host=args.ollama_url)
    llm.warmup()
    checkpoint("D-model-initialization", "after-heavy")
    write(output / "model-state-after-warmup.json", provenance(config, ollama_url=args.ollama_url))
    write(
        output / "capabilities.json",
        {
            "default_stt": "Moonshine is English-only; these runs explicitly select Faster-Whisper small",
            "session_routing": "configured language, no automatic live language switching",
            "acoustic_id": "Whisper decode metadata evaluated separately with no language supplied",
            "stt": stt.model_info,
            "tts": tts.model_info,
            "voices": {language: tts.resolve_voice(language) for language in languages.values()},
            "model_voice_inventory": sorted(tts._available_voices),
            "other_languages": "Spanish and Hinglish mappings exist but are outside this dataset evaluation; no Marathi TTS claim",
        },
    )
    rows = []
    for name, language in languages.items():
        clips = [r for r in datasets[name]["clips"] if r["split"] == "validation"][:1] + [
            r for r in datasets[name]["clips"] if r["split"] == "test"
        ][: args.count]
        for clip in clips:
            checkpoint("D-" + clip["file"], "before-heavy")
            path = Path(args.dataset_dir) / clip["file"]
            if sha256(path) != clip["sha256"]:
                raise RuntimeError("Dataset checksum mismatch")
            audio, rate = sf.read(path, dtype="float32")
            row = {
                "clip": clip,
                "language": language,
                "warmup": clip["split"] == "validation",
                "status": "started",
                "errors": [],
            }
            for mode, supplied in [("stt", language), ("auto", None)]:
                start = time.perf_counter_ns()
                try:
                    decoded = stt.transcribe_with_metadata((rate, audio), language=supplied)
                    row[mode] = decoded | score(clip["reference"], decoded["text"])
                except Exception as exc:
                    row[mode] = {"text": "", "language": None} | score(clip["reference"], "")
                    row["errors"].append(
                        {"stage": mode, "type": type(exc).__name__, "message": str(exc)}
                    )
                row[mode]["ms"] = (time.perf_counter_ns() - start) / 1e6
            start = time.perf_counter_ns()
            try:
                chunks = list(tts.synthesize(clip["raw_reference"], language=language))
                row["reference_tts_ms"] = (time.perf_counter_ns() - start) / 1e6
                generated = np.concatenate([np.asarray(chunk[1]).ravel() for chunk in chunks])
                generated_rate = chunks[0][0]
                if not len(generated) or not np.max(np.abs(generated)):
                    raise RuntimeError("Empty reference speech")
                target = audio_dir / (clip["file"].removesuffix(".wav") + "-reference-tts.wav")
                sf.write(target, generated, generated_rate)
                decoded = stt.transcribe_with_metadata(
                    (generated_rate, generated), language=language
                )
                row["round_trip"] = decoded | score(clip["reference"], decoded["text"])
                row["round_trip"]["audio_sha256"] = sha256(target)
            except Exception as exc:
                row["round_trip"] = {"text": ""} | score(clip["reference"], "")
                row["errors"].append(
                    {"stage": "round_trip", "type": type(exc).__name__, "message": str(exc)}
                )
            session = Session(language=language)
            session.trace = TurnTrace(session.id, language)
            pipeline = Pipeline(
                stt=stt,
                llm=llm,
                tts=tts,
                system_prompt=AgentConfig().system_prompt,
                max_tokens=60,
                temperature=0,
            )
            start = time.perf_counter_ns()
            first_ms = None
            chunks = []
            try:
                for chunk_rate, pcm in pipeline.run(session, (rate, audio)):
                    row["output_sample_rate"] = chunk_rate
                    if len(pcm) and np.max(np.abs(pcm)):
                        if first_ms is None:
                            first_ms = (time.perf_counter_ns() - start) / 1e6
                        chunks.append(np.asarray(pcm).ravel())
                row["buffer_to_first_pcm_ms"] = first_ms
                row["pipeline_completed"] = len(session.history) == 2
                row["reply"] = session.history[-1]["content"] if session.history else ""
                if chunks:
                    rendered = np.concatenate(chunks)
                    target = audio_dir / (clip["file"].removesuffix(".wav") + "-reply.wav")
                    sf.write(target, rendered, chunk_rate)
                    row["reply_audio_sha256"] = sha256(target)
                    row["reply_acoustic_id"] = stt.transcribe_with_metadata((chunk_rate, rendered))
                row["status"] = (
                    "completed"
                    if first_ms is not None and row["pipeline_completed"]
                    else "incomplete_turn"
                )
            except Exception as exc:
                row["status"] = "pipeline_error"
                row["errors"].append(
                    {"stage": "pipeline", "type": type(exc).__name__, "message": str(exc)}
                )
            row["events"] = [
                event for event in STORE.snapshot() if event["trace_id"] == session.trace.id
            ]
            rows.append(row)
            with (output / "clips.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            checkpoint("D-" + clip["file"], "after-heavy")
            print(
                clip["file"],
                row["status"],
                row["stt"]["wer"]["rate"],
                row["auto"]["language"],
                flush=True,
            )
    write(output / "clips.json", rows)
    summary = {}
    for language in languages.values():
        selected = [row for row in rows if row["language"] == language and not row["warmup"]]
        valid = [row["buffer_to_first_pcm_ms"] for row in selected if row["status"] == "completed"]
        summary[language] = {
            "attempted": len(selected),
            "completed": sum(row["status"] == "completed" for row in selected),
            "clips_with_errors": sum(bool(row["errors"]) for row in selected),
            "stt_wer": pooled([row["stt"] for row in selected], "wer"),
            "stt_cer": pooled([row["stt"] for row in selected], "cer"),
            "round_trip_wer": pooled([row["round_trip"] for row in selected], "wer"),
            "round_trip_cer": pooled([row["round_trip"] for row in selected], "cer"),
            "acoustic_id": {
                "correct": sum(row["auto"]["language"] == language for row in selected),
                "total": len(selected),
                "predictions": {
                    str(pred): sum(row["auto"]["language"] == pred for row in selected)
                    for pred in {row["auto"]["language"] for row in selected}
                },
            },
            "reply_acoustic_id": {
                "correct": sum(
                    row.get("reply_acoustic_id", {}).get("language") == language
                    for row in selected
                ),
                "total": len(selected),
            },
            "buffer_to_first_pcm_ms": {
                "n": len(valid),
                "p50": float(np.percentile(valid, 50)) if valid else None,
                "p95": float(np.percentile(valid, 95)) if valid else None,
                "min": min(valid) if valid else None,
                "max": max(valid) if valid else None,
            },
        }
    write(output / "summary.json", summary)
    with (output / "clips.csv").open("w", newline="", encoding="utf8") as stream:
        columns = [
            "language",
            "clip",
            "warmup",
            "status",
            "stt_errors",
            "stt_words",
            "round_trip_errors",
            "round_trip_words",
            "detected_language",
            "reply_detected_language",
            "buffer_to_first_pcm_ms",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "language": row["language"],
                    "clip": row["clip"]["file"],
                    "warmup": row["warmup"],
                    "status": row["status"],
                    "stt_errors": row["stt"]["wer"]["errors"],
                    "stt_words": row["stt"]["wer"]["reference_units"],
                    "round_trip_errors": row["round_trip"]["wer"]["errors"],
                    "round_trip_words": row["round_trip"]["wer"]["reference_units"],
                    "detected_language": row["auto"]["language"],
                    "reply_detected_language": row.get("reply_acoustic_id", {}).get("language"),
                    "buffer_to_first_pcm_ms": row.get("buffer_to_first_pcm_ms"),
                }
            )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    checkpoint("D-language-evaluation", "start")
    try:
        main()
    finally:
        checkpoint("D-language-evaluation", "end")
