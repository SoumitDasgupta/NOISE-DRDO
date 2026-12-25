"""Phase 2 tests: SNR, SI-SNR, STOI, PESQ-WB, and efficiency metrics."""

import numpy as np

from noise_drdo.metrics.perceptual import compute_pesq_wb, compute_stoi
from noise_drdo.metrics.snr import si_snr_db, si_snr_improvement_db, snr_db, snr_improvement_db


def test_snr_and_sisnr_identities() -> None:
    rng = np.random.default_rng(42)
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    clean = 0.3 * np.sin(2 * np.pi * 300.0 * t).astype(np.float32)
    noise = 0.1 * rng.standard_normal(sr).astype(np.float32)
    noisy = clean + noise

    assert snr_db(clean, clean) > 60.0
    assert si_snr_db(2.5 * clean, clean) > 60.0  # scale invariance
    assert snr_improvement_db(clean, noisy, clean) > 5.0
    assert si_snr_improvement_db(clean, noisy, clean) > 5.0


def test_stoi_and_pesq_clean_vs_noisy() -> None:
    rng = np.random.default_rng(42)
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    clean = 0.3 * np.sin(2 * np.pi * 350.0 * t).astype(np.float32)
    noisy = clean + 0.2 * rng.standard_normal(len(clean)).astype(np.float32)

    assert compute_stoi(clean, clean, sr) > 0.99
    assert compute_stoi(clean, noisy, sr) < 0.95

    import pytest

    pytest.importorskip("pesq")
    assert compute_pesq_wb(clean, clean, sr) > 4.0
