"""Causal energy-ratio transient detector and fast gain-reduction impulse handler."""

from __future__ import annotations

import numpy as np


class ImpulseHandler:
    """Detects gunshot-like transients per frame and applies fast gain reduction."""

    def __init__(
        self,
        frame_size: int = 160,
        energy_ratio_thresh: float = 6.0,
        min_peak: float = 0.25,
        attenuation: float = 0.1,
        release_coeff: float = 0.7,
        bg_ema: float = 0.95,
    ) -> None:
        self.frame_size = frame_size
        self.energy_ratio_thresh = energy_ratio_thresh
        self.min_peak = min_peak
        self.attenuation = attenuation
        self.release_coeff = release_coeff
        self.bg_ema = bg_ema
        self.reset()

    def reset(self) -> None:
        """Reset internal running background energy and gain state."""
        self.bg_energy: float | None = None
        self.gain: float = 1.0

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        """Process one causal frame and return (suppressed_frame, is_impulse)."""
        x = frame.astype(np.float32, copy=False)
        energy = float(np.mean(x**2)) + 1e-10
        peak = float(np.max(np.abs(x)))

        if self.bg_energy is None:
            self.bg_energy = energy

        is_impulse = (energy / (self.bg_energy + 1e-10) > self.energy_ratio_thresh) and (
            peak >= self.min_peak
        )

        if is_impulse:
            self.gain = self.attenuation
        else:
            self.gain = self.release_coeff * self.gain + (1.0 - self.release_coeff) * 1.0
            self.bg_energy = self.bg_ema * self.bg_energy + (1.0 - self.bg_ema) * energy

        return (x * self.gain).astype(np.float32), is_impulse

    def process(self, signal: np.ndarray) -> tuple[np.ndarray, list[bool]]:
        """Process a full 1D signal frame-by-frame."""
        self.reset()
        n = len(signal)
        out = np.zeros(n, dtype=np.float32)
        flags: list[bool] = []
        for start in range(0, n, self.frame_size):
            end = min(start + self.frame_size, n)
            y_f, flag = self.process_frame(signal[start:end])
            out[start:end] = y_f
            flags.append(flag)
        return out, flags

