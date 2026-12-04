# ruff: noqa: E402
"""Replay an interrupt over WebRTC and timestamp real local device playout."""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import time
from fractions import Fraction
from pathlib import Path
from uuid import uuid4

from vaak.runtime import checkpoint, configure_runtime

configure_runtime()

import av
import httpx
import numpy as np
import sounddevice as sd
import soundfile as sf
from aiortc import AudioStreamTrack, RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from faster_whisper.vad import VadOptions, get_speech_timestamps
from scipy.signal import resample_poly

from benchmarks.evidence import provenance, server_configuration, sha256


class ReplayTrack(AudioStreamTrack):
    def __init__(self, audio: np.ndarray):
        super().__init__()
        self.audio = audio
        self.position = 0
        self.start_ns = None
        self.interrupt_audio = None
        self.interrupt_position = None
        self.interrupt_onset_sample = None
        self.interrupt_onset_ns = None
        self.interrupt_sent = asyncio.Event()
        self.packet_times = []
        self.lead = 48000

    async def recv(self):
        if self.start_ns is None:
            self.start_ns = time.perf_counter_ns()
        await asyncio.sleep(
            max(0, (self.start_ns + self.position / 48000 * 1e9 - time.perf_counter_ns()) / 1e9)
        )
        emitted_ns = time.perf_counter_ns()
        self.packet_times.append({"sample_position": self.position, "emitted_ns": emitted_ns})
        if (
            self.interrupt_onset_sample is not None
            and self.position <= self.interrupt_onset_sample < self.position + 960
        ):
            self.interrupt_onset_ns = emitted_ns + int(
                (self.interrupt_onset_sample - self.position) / 48000 * 1e9
            )
            self.interrupt_sent.set()
        values = np.zeros(960, dtype=np.float32)
        for audio, start in [
            (self.audio, self.lead),
            (self.interrupt_audio, self.interrupt_position),
        ]:
            if audio is None or start is None:
                continue
            left, right = max(self.position, start), min(self.position + 960, start + len(audio))
            if right > left:
                values[left - self.position : right - self.position] = audio[
                    left - start : right - start
                ]
        frame = av.AudioFrame.from_ndarray(
            (np.clip(values, -1, 1) * 32767).astype(np.int16).reshape(1, -1),
            format="s16",
            layout="mono",
        )
        frame.sample_rate, frame.pts, frame.time_base = 48000, self.position, Fraction(1, 48000)
        self.position += 960
        return frame

    def inject(self, audio, onset_seconds):
        self.interrupt_audio = audio
        self.interrupt_position = self.position + 3 * 960
        self.interrupt_onset_sample = self.interrupt_position + int(onset_seconds * 48000)
        return self.start_ns + int(self.interrupt_position / 48000 * 1e9)


class DevicePlayout:
    def __init__(self, device: int):
        self.queue = queue.SimpleQueue()
        self.pending = np.zeros(0, dtype=np.float32)
        self.rows = []
        self.first = threading.Event()
        self.first_ns = None
        self.stream = sd.OutputStream(
            device=device,
            samplerate=48000,
            channels=2,
            dtype="float32",
            blocksize=960,
            latency="low",
            callback=self.callback,
        )

    def callback(self, output, frames, timing, status):
        now = time.perf_counter_ns()
        while len(self.pending) < frames:
            try:
                self.pending = np.concatenate([self.pending, self.queue.get_nowait()])
            except queue.Empty:
                break
        values = np.zeros(frames, dtype=np.float32)
        count = min(len(self.pending), frames)
        values[:count], self.pending = self.pending[:count], self.pending[count:]
        # Fixed playback gain affects listening volume, never timing thresholds.
        output[:] = (values * 0.2).reshape(-1, 1)
        active = np.flatnonzero(np.abs(values) > 0.003)
        dac_ns = now + int((timing.outputBufferDacTime - timing.currentTime) * 1e9)
        self.rows.append(
            {
                "callback_ns": now,
                "dac_start_ns": dac_ns,
                "portaudio_current_time": timing.currentTime,
                "portaudio_dac_time": timing.outputBufferDacTime,
                "frames": frames,
                "active_first": int(active[0]) if len(active) else None,
                "active_last": int(active[-1]) if len(active) else None,
                "rms": float(np.sqrt(np.mean(values**2))),
                "status": str(status),
                "queued_frames_after": len(self.pending),
            }
        )
        if len(active) and self.first_ns is None:
            self.first_ns = dac_ns + int(active[0] / 48000 * 1e9)
            self.first.set()


async def replay(
    url: str, clip: Path, device: int, interrupted: bool, output: Path, name: str
) -> dict:
    values, rate = sf.read(clip, dtype="float32")
    values = resample_poly(values, 48000, rate).astype(np.float32)
    reference = get_speech_timestamps(resample_poly(values, 1, 3), VadOptions(speech_pad_ms=0))
    if not reference:
        raise RuntimeError("No reference speech")
    onset = reference[0]["start"] / 16000
    track = ReplayTrack(values)
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    channel = peer.createDataChannel("text")
    messages = []
    channel_open = asyncio.Event()
    channel.on("open", channel_open.set)
    channel.on(
        "message",
        lambda message: messages.append(
            {"received_ns": time.perf_counter_ns(), "message": json.loads(message)}
        ),
    )
    peer.addTrack(track)
    player = DevicePlayout(device)
    tasks, received = [], []

    @peer.on("track")
    def on_track(remote):
        async def consume():
            converter = av.AudioResampler(format="fltp", layout="mono", rate=48000)
            while True:
                frame = await remote.recv()
                for decoded in converter.resample(frame):
                    pcm = decoded.to_ndarray().ravel()
                    player.queue.put(pcm)
                    received.append(pcm.copy())

        tasks.append(asyncio.create_task(consume()))

    row = {
        "trial_id": name,
        "interrupted": interrupted,
        "clip": clip.name,
        "sha256": sha256(clip),
        "reference_first_speech_sample_16khz": reference[0]["start"],
        "status": "started",
    }
    player.stream.start()
    try:
        await peer.setLocalDescription(await peer.createOffer())
        async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
            answer = (
                await client.post(
                    url + "/webrtc/offer",
                    json={
                        "sdp": peer.localDescription.sdp,
                        "type": peer.localDescription.type,
                        "webrtc_id": str(uuid4()),
                    },
                )
            ).json()
        if "sdp" not in answer:
            raise RuntimeError("WebRTC offer rejected: " + json.dumps(answer))
        await peer.setRemoteDescription(
            RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
        )
        await asyncio.wait_for(channel_open.wait(), timeout=15)
        heard = await asyncio.to_thread(player.first.wait, 45)
        if not heard:
            raise TimeoutError("No device speech output")
        await asyncio.sleep(max(0, (player.first_ns + 500_000_000 - time.perf_counter_ns()) / 1e9))
        if interrupted:
            injected = track.inject(values, onset)
            row["scheduled_interrupt_onset_ns"] = injected + int(onset * 1e9)
            await asyncio.wait_for(track.interrupt_sent.wait(), timeout=5)
            row["interrupt_speech_onset_ns"] = track.interrupt_onset_ns
        else:
            # Matched control uses the same hypothetical onset relative to playout.
            row["interrupt_speech_onset_ns"] = (
                time.perf_counter_ns() + 60_000_000 + int(onset * 1e9)
            )
        row["first_device_audio_ns"] = player.first_ns
        row["observation_end_ns"] = row["interrupt_speech_onset_ns"] + 6_000_000_000
        await asyncio.sleep(
            max(0, (row["observation_end_ns"] + 500_000_000 - time.perf_counter_ns()) / 1e9)
        )
        activity = [
            record["dac_start_ns"] + int(record["active_last"] / 48000 * 1e9)
            for record in player.rows
            if record["active_last"] is not None
            and record["dac_start_ns"] < row["observation_end_ns"]
        ]
        row["last_old_device_audio_ns"] = max(activity) if activity else None
        row["stop_after_interrupt_ms"] = (
            (max(activity) - row["interrupt_speech_onset_ns"]) / 1e6 if activity else None
        )
        row["silent_tail_ms"] = (
            (row["observation_end_ns"] - max(activity)) / 1e6 if activity else None
        )
        row["status"] = "observed" if activity else "no_activity"
    except Exception as exc:
        row["status"] = "error"
        row["error_type"], row["error"] = type(exc).__name__, str(exc)
    finally:
        await peer.close()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        player.stream.stop()
        player.stream.close()
    row["messages"] = messages
    row["device_callbacks"] = player.rows
    row["input_packet_times"] = track.packet_times
    row["playout_underflows"] = sum(
        bool(record["status"])
        for record in player.rows
        if row.get("first_device_audio_ns", float("inf"))
        <= record["dac_start_ns"]
        <= row.get("observation_end_ns", 0)
    )
    if received:
        sf.write(output / (name + ".wav"), np.concatenate(received), 48000)
    return row


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--clip", default="docs/runtime/datasets/fleurs/en_us-validation-0.wav")
    parser.add_argument("--output", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--device", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    output, audio = Path(args.output), Path(args.audio_dir)
    output.mkdir(parents=True, exist_ok=False)
    audio.mkdir(parents=True, exist_ok=True)
    info = provenance(vars(args), ollama_url=args.ollama_url)
    info["audio_device"] = dict(sd.query_devices(args.device))
    info["agent_configuration"] = server_configuration(args.url)
    info["protocol"] = {
        "transport": "local WebRTC with host-only client ICE; paced public recorded utterance",
        "boundary": "detector-derived first interrupt speech sample sent -> last active old-response sample at PortAudio-reported device DAC time; no microphone acoustic loopback",
        "reference": "https://python-sounddevice.readthedocs.io/en/latest/api/streams.html",
        "interrupt_delay_from_first_playout_ms": 500,
        "target_stop_ms": 1000,
        "observation_seconds_after_onset": 6,
        "activity_threshold_absolute_pcm": 0.003,
        "matching": "each interrupt paired with independent no-interrupt control; same clip/session configuration; alternating order; qualify only earlier stop by >=300 ms and silent tail >=300 ms; device underflows retained",
    }
    (output / "manifest.json").write_text(json.dumps(info, indent=2))
    rows = []
    for repeat in range(args.repeats):
        for interrupted in [False, True] if repeat % 2 == 0 else [True, False]:
            checkpoint("E-barge-in", "before-heavy")
            row = await replay(
                args.url,
                Path(args.clip),
                args.device,
                interrupted,
                audio,
                f"repeat{repeat}-interrupt{interrupted}",
            )
            row["repeat"] = repeat
            rows.append(row)
            with (output / "trials.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(row) + "\n")
            checkpoint("E-barge-in", "after-heavy")
            print(row["trial_id"], row["status"], row.get("stop_after_interrupt_ms"), flush=True)
    pairs = []
    for repeat in range(args.repeats):
        control = next(row for row in rows if row["repeat"] == repeat and not row["interrupted"])
        interrupt = next(row for row in rows if row["repeat"] == repeat and row["interrupted"])
        c, i = control.get("stop_after_interrupt_ms"), interrupt.get("stop_after_interrupt_ms")
        earlier = c - i if c is not None and i is not None else None
        valid = (
            interrupt["status"] == "observed"
            and control["status"] == "observed"
            and earlier >= 300
            and interrupt["silent_tail_ms"] >= 300
            and i >= 0
            and not control["playout_underflows"]
            and not interrupt["playout_underflows"]
        )
        pairs.append(
            {
                "repeat": repeat,
                "control_stop_ms": c,
                "interrupted_stop_ms": i,
                "earlier_than_control_ms": earlier,
                "qualified_cancellation": valid,
                "meets_target": valid and i <= 1000,
            }
        )
    valid = [row["interrupted_stop_ms"] for row in pairs if row["qualified_cancellation"]]
    summary = {
        "attempted_pairs": len(pairs),
        "qualified_cancellations": len(valid),
        "target_stop_ms": 1000,
        "pairs": pairs,
        "p50_ms": float(np.percentile(valid, 50)) if valid else None,
        "p95_ms": float(np.percentile(valid, 95)) if valid else None,
        "min_ms": min(valid) if valid else None,
        "max_ms": max(valid) if valid else None,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    checkpoint("E-barge-in", "start")
    try:
        asyncio.run(main())
    finally:
        checkpoint("E-barge-in", "end")
