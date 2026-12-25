"""Audio mixing, RIR reverberation, impulsive overlays, and reference-channel simulation."""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve


def rms(x: np.ndarray, eps: float = 1e-8) -> float:
    """Return root-mean-square amplitude of a 1D signal."""
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64) + eps))


def loop_or_crop(x: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Loop or randomly crop a 1D signal to exact target_len samples."""
    if len(x) == 0:
        return np.zeros(target_len, dtype=np.float32)
    if len(x) >= target_len:
        start = int(rng.integers(0, len(x) - target_len + 1))
        return x[start : start + target_len].astype(np.float32, copy=False)
    reps = int(np.ceil(target_len / len(x)))
    tiled = np.tile(x, reps)
    return tiled[:target_len].astype(np.float32, copy=False)


def synthetic_rir(
    sample_rate: int,
    rt60_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a simple causal exponentially decaying room impulse response."""
    length = max(16, int(sample_rate * min(rt60_s, 0.5)))
    t = np.arange(length, dtype=np.float32) / float(sample_rate)
    decay = np.exp(-6.9078 * t / max(rt60_s, 0.05))
    rir = rng.standard_normal(length).astype(np.float32) * decay
    rir[0] = 1.0
    norm = np.sqrt(np.sum(rir**2) + 1e-8)
    return (rir / norm).astype(np.float32)


def apply_reverb(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Convolve signal with a causal RIR and trim to original length."""
    y = fftconvolve(x, rir, mode="full")[: len(x)]
    return y.astype(np.float32)


def place_impulse(
    background: np.ndarray,
    impulse: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Overlay an impulsive clip at a random offset within background."""
    out = background.copy()
    if len(impulse) >= len(out):
        start = 0
        seg = impulse[: len(out)]
    else:
        start = int(rng.integers(0, len(out) - len(impulse) + 1))
        seg = impulse
    out[start : start + len(seg)] += seg
    return out


def simulate_reference_channel(
    noise: np.ndarray,
    clean_speech: np.ndarray,
    rng: np.random.Generator,
    leakage_db_range: tuple[float, float] = (-25.0, -15.0),
    filter_taps: int = 32,
) -> np.ndarray:
    """Simulate a secondary reference microphone: filtered noise + small speech leakage."""
    h = rng.normal(0.0, 1.0, size=filter_taps).astype(np.float32)
    h /= np.sqrt(np.sum(h**2) + 1e-8)
    filtered_noise = fftconvolve(noise, h, mode="full")[: len(noise)].astype(np.float32)

    leakage_db = float(rng.uniform(*leakage_db_range))
    leakage_gain = (rms(filtered_noise) / (rms(clean_speech) + 1e-8)) * (10.0 ** (leakage_db / 20.0))
    return (filtered_noise + leakage_gain * clean_speech).astype(np.float32)


def mix_utterance(
    clean: np.ndarray,
    noise_primary: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    noise_secondary: np.ndarray | None = None,
    is_impulsive_noise: bool = False,
    reverb_prob: float = 0.3,
    clipping_prob: float = 0.1,
    sample_rate: int = 16000,
    sim_reference: bool = True,
    gain_db_range: tuple[float, float] = (-6.0, 6.0),
    rms_normalize: bool = True,
) -> dict[str, np.ndarray]:
    """Create a noisy/clean pair (and optional simulated reference channel) at target SNR."""
    target_len = len(clean)
    clean_proc = clean.astype(np.float32, copy=True)

    if rng.random() < reverb_prob:
        rir = synthetic_rir(sample_rate, float(rng.uniform(0.08, 0.35)), rng)
        clean_proc = apply_reverb(clean_proc, rir)

    if is_impulsive_noise:
        bg = np.zeros(target_len, dtype=np.float32)
        n1 = place_impulse(bg, noise_primary.astype(np.float32), rng)
    else:
        n1 = loop_or_crop(noise_primary, target_len, rng)

    if noise_secondary is not None:
        n2 = loop_or_crop(noise_secondary, target_len, rng)
        w = float(rng.uniform(0.3, 0.7))
        n1 = w * n1 + (1.0 - w) * n2

    speech_rms = rms(clean_proc)
    noise_rms = rms(n1)
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    scaled_noise = n1 * (target_noise_rms / (noise_rms + 1e-8))

    noisy = clean_proc + scaled_noise

    if rng.random() < clipping_prob:
        peak = float(np.max(np.abs(noisy)) + 1e-8)
        thresh = float(rng.uniform(0.7, 0.95)) * peak
        noisy = np.clip(noisy, -thresh, thresh)

    # Random gain augmentation
    if gain_db_range is not None:
        gain = 10.0 ** (float(rng.uniform(*gain_db_range)) / 20.0)
        noisy = noisy * gain
        clean_proc = clean_proc * gain
        scaled_noise = scaled_noise * gain

    # RMS-normalise noisy input and scale clean/noise identically
    if rms_normalize:
        noisy_rms = rms(noisy)
        if noisy_rms > 1e-6:
            norm_scale = 0.1 / noisy_rms
            noisy = noisy * norm_scale
            clean_proc = clean_proc * norm_scale
            scaled_noise = scaled_noise * norm_scale

    # Peak-normalize jointly so neither clean nor noisy clips > 0.99
    joint_peak = max(float(np.max(np.abs(noisy))), float(np.max(np.abs(clean_proc))), 1e-8)
    if joint_peak > 0.99:
        scale = 0.99 / joint_peak
        noisy = noisy * scale
        clean_proc = clean_proc * scale
        scaled_noise = scaled_noise * scale

    result: dict[str, np.ndarray] = {
        "noisy": noisy.astype(np.float32),
        "clean": clean_proc.astype(np.float32),
    }
    if sim_reference:
        result["reference"] = simulate_reference_channel(scaled_noise, clean_proc, rng)
    return result

