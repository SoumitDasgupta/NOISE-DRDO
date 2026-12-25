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


def test_impulse_handler_on_gunshot_clip() -> None:
    from noise_drdo.dsp.impulse.handler import ImpulseHandler

    rng = np.random.default_rng(1)
    sr = 16000
    sig = 0.02 * rng.standard_normal(sr).astype(np.float32)
    # Inject a loud gunshot-like transient at sample 8000
    sig[8000:8160] += 0.9 * np.exp(-np.arange(160) / 25.0).astype(np.float32)

    handler = ImpulseHandler(frame_size=160, energy_ratio_thresh=5.0, min_peak=0.2)
    out, flags = handler.process(sig)
    assert any(flags), "Impulse handler should flag the gunshot frame"
    assert np.max(np.abs(out[8000:8160])) < np.max(np.abs(sig[8000:8160]))


def test_vad_gated_nlms_two_channel() -> None:
    from noise_drdo.dsp.nlms.vad_nlms import VadGatedNLMS
    from noise_drdo.metrics.snr import snr_db

    rng = np.random.default_rng(2)
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    clean = 0.1 * np.sin(2 * np.pi * 400.0 * t).astype(np.float32)
    ref = 0.3 * rng.standard_normal(sr * 2).astype(np.float32)
    # Correlated noise in primary = delayed/scaled ref
    corr_noise = np.roll(ref, 3) * 0.7
    corr_noise[:3] = 0.0
    primary = clean + corr_noise

    nlms = VadGatedNLMS(taps=16, mu=0.2, vad_ratio_thresh=5.0)
    out = nlms.process(primary, ref)
    assert snr_db(out[sr:], clean[sr:]) > snr_db(primary[sr:], clean[sr:]) + 3.0
