"""Causal Butterworth bandpass filter (300-3400 Hz) baseline."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt


def butterworth_bandpass(
    signal: np.ndarray,
    sample_rate: int = 16000,
    low_hz: float = 300.0,
    high_hz: float = 3400.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a causal IIR Butterworth bandpass filter using second-order sections."""
    nyq = 0.5 * sample_rate
    low = max(1e-3, low_hz / nyq)
    high = min(0.999, high_hz / nyq)
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sosfilt(sos, signal.astype(np.float32, copy=False)).astype(np.float32)

