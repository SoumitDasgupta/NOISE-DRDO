"""SNR and Scale-Invariant SNR (SI-SNR) metrics."""

from __future__ import annotations

import numpy as np


def snr_db(estimate: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Compute standard Signal-to-Noise Ratio (dB)."""
    est = estimate.astype(np.float64, copy=False)
    ref = target.astype(np.float64, copy=False)
    n = min(len(est), len(ref))
    est, ref = est[:n], ref[:n]
    noise = est - ref
    return float(10.0 * np.log10((np.sum(ref**2) + eps) / (np.sum(noise**2) + eps)))


def snr_improvement_db(
    enhanced: np.ndarray,
    noisy: np.ndarray,
    clean: np.ndarray,
) -> float:
    """Compute SNR improvement (dB): SNR(enhanced, clean) - SNR(noisy, clean)."""
    return snr_db(enhanced, clean) - snr_db(noisy, clean)


def si_snr_db(estimate: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Scale-Invariant SNR (dB) following Le Roux et al. (2019)."""
    est = estimate.astype(np.float64, copy=False)
    ref = target.astype(np.float64, copy=False)
    n = min(len(est), len(ref))
    est = est[:n] - np.mean(est[:n])
    ref = ref[:n] - np.mean(ref[:n])

    s_target = (np.dot(est, ref) / (np.dot(ref, ref) + eps)) * ref
    e_noise = est - s_target
    return float(10.0 * np.log10((np.sum(s_target**2) + eps) / (np.sum(e_noise**2) + eps)))


def si_snr_improvement_db(
    enhanced: np.ndarray,
    noisy: np.ndarray,
    clean: np.ndarray,
) -> float:
    """Compute SI-SNR improvement (dB): SI-SNR(enhanced, clean) - SI-SNR(noisy, clean)."""
    return si_snr_db(enhanced, clean) - si_snr_db(noisy, clean)

