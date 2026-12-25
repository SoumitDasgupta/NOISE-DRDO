"""Causal LMS and NLMS adaptive noise canceller baselines."""

from __future__ import annotations

import numpy as np


def lms_filter(
    primary: np.ndarray,
    reference: np.ndarray,
    taps: int = 32,
    mu: float = 0.01,
) -> np.ndarray:
    """Causal sample-by-sample LMS adaptive filter."""
    d = primary.astype(np.float32, copy=False)
    x = reference.astype(np.float32, copy=False)
    n = min(len(d), len(x))
    w = np.zeros(taps, dtype=np.float32)
    buf = np.zeros(taps, dtype=np.float32)
    err = np.zeros(n, dtype=np.float32)

    for i in range(n):
        buf[1:] = buf[:-1]
        buf[0] = x[i]
        y = float(np.dot(w, buf))
        e = float(d[i]) - y
        err[i] = e
        w += (2.0 * mu * e) * buf
    return err


def nlms_filter(
    primary: np.ndarray,
    reference: np.ndarray,
    taps: int = 32,
    mu: float = 0.1,
    eps: float = 1e-6,
) -> np.ndarray:
    """Causal sample-by-sample Normalized LMS (NLMS) adaptive filter."""
    d = primary.astype(np.float32, copy=False)
    x = reference.astype(np.float32, copy=False)
    n = min(len(d), len(x))
    w = np.zeros(taps, dtype=np.float32)
    buf = np.zeros(taps, dtype=np.float32)
    err = np.zeros(n, dtype=np.float32)

    for i in range(n):
        buf[1:] = buf[:-1]
        buf[0] = x[i]
        y = float(np.dot(w, buf))
        e = float(d[i]) - y
        err[i] = e
        norm = float(np.dot(buf, buf)) + eps
        w += (mu * e / norm) * buf
    return err

