"""Causal VAD-gated Normalized LMS (NLMS) adaptive filter for residual noise."""

from __future__ import annotations

import numpy as np


class VadGatedNLMS:
    """Reference-microphone NLMS that freezes adaptation when speech is active."""

    def __init__(
        self,
        taps: int = 32,
        mu: float = 0.2,
        eps: float = 1e-6,
        vad_ratio_thresh: float = 2.5,
    ) -> None:
        self.taps = taps
        self.mu = mu
        self.eps = eps
        self.vad_ratio_thresh = vad_ratio_thresh
        self.reset()

    def reset(self) -> None:
        """Reset filter weights and delay buffer."""
        self.w = np.zeros(self.taps, dtype=np.float32)
        self.buf = np.zeros(self.taps, dtype=np.float32)

    def process_block(self, primary: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Process a causal block of primary and reference samples."""
        d = primary.astype(np.float32, copy=False)
        x = reference.astype(np.float32, copy=False)
        n = min(len(d), len(x))
        out = np.zeros(n, dtype=np.float32)

        # Simple causal block-level VAD gate: freeze adaptation if primary >> reference
        p_energy = float(np.mean(d**2)) + 1e-10
        r_energy = float(np.mean(x**2)) + 1e-10
        speech_active = (p_energy / r_energy) > self.vad_ratio_thresh

        for i in range(n):
            self.buf[1:] = self.buf[:-1]
            self.buf[0] = x[i]
            y = float(np.dot(self.w, self.buf))
            e = float(d[i]) - y
            out[i] = e
            if not speech_active:
                norm = float(np.dot(self.buf, self.buf)) + self.eps
                self.w += (self.mu * e / norm) * self.buf

        return out

    def process(
        self,
        primary: np.ndarray,
        reference: np.ndarray,
        block_size: int = 160,
    ) -> np.ndarray:
        """Process full 1D signals in causal blocks."""
        self.reset()
        n = min(len(primary), len(reference))
        out = np.zeros(n, dtype=np.float32)
        for start in range(0, n, block_size):
            end = min(start + block_size, n)
            out[start:end] = self.process_block(primary[start:end], reference[start:end])
        return out

