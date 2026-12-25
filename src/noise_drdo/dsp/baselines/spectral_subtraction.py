"""Causal spectral subtraction with continuous online noise tracking."""

from __future__ import annotations

import numpy as np
from scipy.signal import get_window


def spectral_subtraction(
    signal: np.ndarray,
    sample_rate: int = 16000,
    win_length: int = 320,
    hop_length: int = 160,
    n_fft: int = 512,
    alpha: float = 1.5,
    floor: float = 0.03,
    noise_ema_slow: float = 0.98,
    noise_ema_fast: float = 0.85,
) -> np.ndarray:
    """Causal STFT spectral subtraction with continuous noise-floor tracking.

    Updates the noise power estimate on every frame (faster when frame energy
    is near/below the tracked noise floor, slower during speech-like peaks).
    """
    x = signal.astype(np.float32, copy=False)
    win = get_window("hann", win_length, fftbins=True).astype(np.float32)
    out = np.zeros(len(x) + win_length, dtype=np.float32)
    norm = np.zeros(len(x) + win_length, dtype=np.float32)

    noise_psd: np.ndarray | None = None
    n_frames = max(1, (len(x) - win_length) // hop_length + 1)

    for idx in range(n_frames):
        start = idx * hop_length
        frame = x[start : start + win_length]
        if len(frame) < win_length:
            frame = np.pad(frame, (0, win_length - len(frame)))

        spec = np.fft.rfft(frame * win, n=n_fft)
        mag = np.abs(spec)
        psd = mag**2

        if noise_psd is None:
            noise_psd = psd.copy()
        else:
            # Continuous tracking: adapt faster when current bin is quiet, slower when loud
            is_quiet = psd < 2.0 * noise_psd
            rate = np.where(is_quiet, noise_ema_fast, noise_ema_slow)
            noise_psd = rate * noise_psd + (1.0 - rate) * psd

        clean_mag = np.maximum(mag - alpha * np.sqrt(noise_psd), floor * mag)
        phase = spec / (mag + 1e-8)
        est_frame = np.fft.irfft(clean_mag * phase, n=n_fft)[:win_length] * win

        out[start : start + win_length] += est_frame.astype(np.float32)
        norm[start : start + win_length] += win**2

    valid = norm > 1e-8
    out[valid] /= norm[valid]
    return out[: len(x)]

