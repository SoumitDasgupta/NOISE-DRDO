"""Phase 6 tests: safety limiter, startup ramp, dry-run streaming, and file mode."""

from pathlib import Path

import numpy as np
import soundfile as sf

from noise_drdo.realtime.live_runner import run_dry_run
from noise_drdo.realtime.processor import SafetyOutputLimiter, StreamingPipeline, process_file


def test_safety_limiter_and_ramp() -> None:
    limiter = SafetyOutputLimiter(max_abs=0.95, ramp_samples=320)
    loud = np.ones(160, dtype=np.float32) * 5.0
    out1 = limiter.process(loud)
    assert out1[0] == 0.0  # start-up ramp begins at 0
    assert np.max(np.abs(out1)) <= 0.95


def test_dry_run_and_file_mode_without_hardware(tmp_path: Path) -> None:
    pipe = StreamingPipeline(onnx_path=None)
    stats = run_dry_run(pipe, n_blocks=20)
    assert stats["blocks"] == 20.0
    assert stats["mean_ms"] >= 0.0

    in_wav = tmp_path / "in.wav"
    out_wav = tmp_path / "out.wav"
    sf.write(in_wav, 0.1 * np.random.randn(1600).astype(np.float32), 16000)
    process_file(in_wav, out_wav, pipe)
    assert out_wav.exists()
    y, sr = sf.read(out_wav, dtype="float32")
    assert sr == 16000 and len(y) == 1600
