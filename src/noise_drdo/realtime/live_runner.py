"""Live sounddevice runner with --list-devices, --dry-run, --file, and --live modes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np

from noise_drdo.realtime.processor import StreamingPipeline, process_file


def list_audio_devices() -> None:
    """Print available PortAudio devices via sounddevice."""
    import sounddevice as sd

    print(sd.query_devices())


def run_dry_run(pipeline: StreamingPipeline, n_blocks: int = 100) -> dict[str, float]:
    """Simulate real-time 160-sample block streaming without audio hardware."""
    rng = np.random.default_rng(0)
    times_ms: list[float] = []
    for _ in range(n_blocks):
        blk = (0.1 * rng.standard_normal(pipeline.hop_length)).astype(np.float32)
        t0 = time.perf_counter()
        _ = pipeline.process_block(blk)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "blocks": float(n_blocks),
        "mean_ms": round(float(np.mean(times_ms)), 4),
        "p99_ms": round(float(np.percentile(times_ms, 99)), 4),
    }


def run_live(
    pipeline: StreamingPipeline,
    in_dev: Optional[int] = None,
    out_dev: Optional[int] = None,
    channels_in: int = 1,
) -> None:
    """Run live full-duplex audio stream with xrun counter."""
    import sounddevice as sd

    xruns = 0

    def callback(indata: np.ndarray, outdata: np.ndarray, frames: int, time_info, status) -> None:
        nonlocal xruns
        if status:
            xruns += 1
        primary = indata[:, 0]
        ref = indata[:, 1] if indata.shape[1] > 1 else None
        enhanced = pipeline.process_block(primary, ref)
        outdata[:, 0] = enhanced

    with sd.Stream(
        samplerate=pipeline.sample_rate,
        blocksize=pipeline.hop_length,
        device=(in_dev, out_dev),
        channels=(channels_in, 1),
        dtype="float32",
        callback=callback,
    ):
        print(f"Live ANC running (16 kHz, {pipeline.hop_length}-sample blocks). Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print(f"\nStopped. Total xruns: {xruns}")

