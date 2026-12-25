"""Latency, Real-Time Factor (RTF), parameter count, and model size metrics."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch


def count_parameters(model: torch.nn.Module) -> int:
    """Return total number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: torch.nn.Module) -> float:
    """Return parameter memory footprint in megabytes."""
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return float(total_bytes / (1024 * 1024))


def measure_rtf_and_latency(
    fn: Callable[[np.ndarray], np.ndarray],
    signal: np.ndarray,
    sample_rate: int = 16000,
    algorithmic_latency_ms: float = 20.0,
) -> dict[str, float]:
    """Measure processing time, Real-Time Factor (RTF), and total latency."""
    audio_sec = len(signal) / float(sample_rate)
    t0 = time.perf_counter()
    _ = fn(signal)
    elapsed_sec = time.perf_counter() - t0
    rtf = elapsed_sec / max(audio_sec, 1e-8)
    return {
        "elapsed_ms": elapsed_sec * 1000.0,
        "rtf": rtf,
        "algorithmic_latency_ms": algorithmic_latency_ms,
    }

