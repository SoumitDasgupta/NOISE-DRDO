"""ONNX Runtime CPU / TensorRT per-block latency and RTF benchmark."""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import numpy as np


def benchmark_onnx(
    onnx_path: Path,
    in_channels: int = 2,
    n_freq_bins: int = 257,
    gru_layers: int = 1,
    gru_hidden: int = 64,
    hop_ms: float = 10.0,
    n_blocks: int = 200,
    warmup: int = 20,
    provider: str = "CPUExecutionProvider",
) -> dict[str, float]:
    """Benchmark mean/p99 block time, RTF, and peak traced Python memory."""
    import onnxruntime as ort

    avail = ort.get_available_providers()
    providers = [provider] if provider in avail else ["CPUExecutionProvider"]

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)

    frame = np.random.randn(1, in_channels, n_freq_bins, 1).astype(np.float32)
    state = np.zeros((gru_layers, 1, gru_hidden), dtype=np.float32)

    for _ in range(warmup):
        _, state = sess.run(["enhanced_ri", "state_out"], {"frame_ri": frame, "state_in": state})

    tracemalloc.start()
    times_ms: list[float] = []
    for _ in range(n_blocks):
        t0 = time.perf_counter()
        _, state = sess.run(["enhanced_ri", "state_out"], {"frame_ri": frame, "state_in": state})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    mean_ms = float(np.mean(times_ms))
    p99_ms = float(np.percentile(times_ms, 99))
    return {
        "mean_ms": round(mean_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "rtf": round(mean_ms / hop_ms, 4),
        "peak_mem_mb": round(peak_bytes / (1024 * 1024), 3),
    }

