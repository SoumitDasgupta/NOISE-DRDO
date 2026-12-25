"""Causal Wiener filter with decision-directed a-priori SNR estimation."""

from __future__ import annotations

import numpy as np
from scipy.signal import get_window


def wiener_filter(
    signal: np.ndarray,
    sample_rate: int = 16000,
    win_length: int = 320,
    hop_length: int = 160,
    n_fft: int = 512,
    dd_alpha: float = 0.96,
    gain_floor: float = 0.03,
) -> np.ndarray:
    """Causal STFT Wiener filter with continuous noise PSD tracking."""
    x = signal.astype(np.float32, copy=False)
    win = get_window("hann", win_length, fftbins=True).astype(np.float32)
    out = np.zeros(len(x) + win_length, dtype=np.float32)
    norm = np.zeros(len(x) + win_length, dtype=np.float32)

    noise_psd: np.ndarray | None = None
    prev_clean_psd: np.ndarray | None = None
    n_frames = max(1, (len(x) - win_length) // hop_length + 1)

    for idx in range(n_frames):
        start = idx * hop_length
        frame = x[start : start + win_length]
        if len(frame) < win_length:
            frame = np.pad(frame, (0, win_length - len(frame)))

        spec = np.fft.rfft(frame * win, n=n_fft)
        psd = np.abs(spec) ** 2

        if noise_psd is None:
            noise_psd = psd.copy()
            prev_clean_psd = psd.copy()
        else:
            is_quiet = psd < 2.0 * noise_psd
            rate = np.where(is_quiet, 0.85, 0.98)
            noise_psd = rate * noise_psd + (1.0 - rate) * psd

        post_snr = np.maximum(psd / (noise_psd + 1e-8) - 1.0, 0.0)
        prior_snr = dd_alpha * (prev_clean_psd / (noise_psd + 1e-8)) + (1.0 - dd_alpha) * post_snr
        gain = np.maximum(prior_snr / (1.0 + prior_snr), gain_floor)

        est_spec = spec * gain
        prev_clean_psd = np.abs(est_spec) ** 2
        est_frame = np.fft.irfft(est_spec, n=n_fft)[:win_length] * win

        out[start : start + win_length] += est_frame.astype(np.float32)
        norm[start : start + win_length] += win**2

    valid = norm > 1e-8
    out[valid] /= norm[valid]
    return out[: len(x)]

