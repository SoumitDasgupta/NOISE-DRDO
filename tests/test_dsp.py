"""Phase 2 tests: causal classical DSP baselines."""

import numpy as np

from noise_drdo.dsp.baselines.adaptive import lms_filter, nlms_filter
from noise_drdo.dsp.baselines.butterworth import butterworth_bandpass
from noise_drdo.dsp.baselines.spectral_subtraction import spectral_subtraction
from noise_drdo.dsp.baselines.wiener import wiener_filter


def test_classical_baselines_causal_and_finite() -> None:
    rng = np.random.default_rng(0)
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    clean = 0.3 * np.sin(2 * np.pi * 500.0 * t).astype(np.float32)
    noise = 0.1 * rng.standard_normal(sr).astype(np.float32)
    noisy = clean + noise
    ref = noise * 0.8

    for fn in (butterworth_bandpass, spectral_subtraction, wiener_filter):
        y = fn(noisy)
        assert y.shape == noisy.shape
        assert np.isfinite(y).all()

        # Causality check: changing future samples must not change earlier outputs
        noisy_mod = noisy.copy()
        noisy_mod[8000:] += 5.0
        y_mod = fn(noisy_mod)
        np.testing.assert_allclose(y[:4000], y_mod[:4000], atol=1e-5)

    y_lms = lms_filter(noisy, ref)
    y_nlms = nlms_filter(noisy, ref)
    assert y_lms.shape == noisy.shape and np.isfinite(y_lms).all()
    assert y_nlms.shape == noisy.shape and np.isfinite(y_nlms).all()
