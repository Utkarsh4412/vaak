"""Local Silero v6 adapter for the FastRTC pause detector protocol."""

from __future__ import annotations

import hashlib
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np
from faster_whisper.utils import get_assets_path
from faster_whisper.vad import VadOptions, get_speech_timestamps, get_vad_model
from scipy.signal import resample_poly


class LocalVad:
    def __init__(self) -> None:
        get_vad_model()
        model_file = Path(get_assets_path()) / "silero_vad_v6.onnx"
        self.model_info = {
            "model": "Silero v6 bundled with faster-whisper",
            "package_version": version("faster-whisper"),
            "sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        }

    def warmup(self) -> None:
        self.vad((16000, np.zeros(16000, dtype=np.float32)), None)

    def vad(self, audio, options):
        rate, samples = audio
        samples = np.asarray(samples).squeeze()
        if samples.dtype == np.int16:
            samples = samples.astype(np.float32) / 32768.0
        else:
            samples = samples.astype(np.float32)
        if rate != 16000:
            divisor = math.gcd(rate, 16000)
            samples = resample_poly(samples, 16000 // divisor, rate // divisor).astype(np.float32)
        vad_options = VadOptions(
            threshold=getattr(options, "threshold", 0.5),
            min_speech_duration_ms=getattr(options, "min_speech_duration_ms", 250),
            min_silence_duration_ms=getattr(options, "min_silence_duration_ms", 500),
            speech_pad_ms=0,
        )
        chunks = get_speech_timestamps(samples, vad_options)
        duration = sum(chunk["end"] - chunk["start"] for chunk in chunks) / 16000
        return duration, chunks
