"""Perceptual speech metrics: STOI (pystoi) and PESQ wideband (pesq)."""

from __future__ import annotations

import numpy as np


def compute_stoi(clean: np.ndarray, estimate: np.ndarray, sample_rate: int = 16000) -> float:
    """Compute Short-Time Objective Intelligibility (STOI, range 0..1)."""
    from pystoi import stoi  # type: ignore[import-untyped]

    n = min(len(clean), len(estimate))
    return float(stoi(clean[:n], estimate[:n], sample_rate, extended=False))


def compute_pesq_wb(clean: np.ndarray, estimate: np.ndarray, sample_rate: int = 16000) -> float:
    """Compute Wideband PESQ (ITU-T P.862.2, range ~1.0..4.5)."""
    from pesq import pesq  # type: ignore[import-untyped]

    n = min(len(clean), len(estimate))
    return float(pesq(sample_rate, clean[:n], estimate[:n], "wb"))

