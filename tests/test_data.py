"""Phase 1 tests: taxonomy, downloader guard, mixer, manifest splits, leakage, dataset."""

from pathlib import Path

import numpy as np
import pytest

from noise_drdo.data.dataset import NoiseItem, OnTheFlyMixDataset, SpeechItem
from noise_drdo.data.download import TWO_GB_BYTES, download_file
from noise_drdo.data.manifest import (
    ManifestRow,
    build_disjoint_splits,
    check_no_leakage,
    read_manifest,
    write_manifest,
)
from noise_drdo.data.mixer import mix_utterance
from noise_drdo.data.taxonomy import get_noise_category, is_impulsive


def test_taxonomy_categories() -> None:
    assert get_noise_category("engine") == "stationary"
    assert get_noise_category("helicopter") == "non_stationary"
    assert get_noise_category("gunshot") == "impulsive"
    assert is_impulsive("artillery") is True
    assert is_impulsive("wind") is False
    with pytest.raises(ValueError):
        get_noise_category("unknown_noise")


def test_download_large_guard(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        download_file(
            url="https://example.com/big.tar.gz",
            dest=tmp_path / "big.tar.gz",
            approx_bytes=TWO_GB_BYTES + 1,
            confirm_large=False,
        )


def test_mixer_outputs_and_reference() -> None:
    rng = np.random.default_rng(123)
    sr = 16000
    clean = 0.2 * np.sin(2 * np.pi * 220.0 * np.arange(sr * 3) / sr).astype(np.float32)
    noise = 0.1 * rng.standard_normal(sr * 2).astype(np.float32)
    out = mix_utterance(
        clean=clean,
        noise_primary=noise,
        snr_db=5.0,
        rng=rng,
        is_impulsive_noise=False,
        reverb_prob=0.0,
        clipping_prob=0.0,
        sim_reference=True,
    )
    assert set(out.keys()) == {"noisy", "clean", "reference"}
    assert out["noisy"].shape == clean.shape
    assert out["reference"].shape == clean.shape
    assert np.isfinite(out["noisy"]).all()


def test_disjoint_splits_and_leakage_detection(tmp_path: Path) -> None:
    speakers = [f"spk_{i}" for i in range(10)]
    clips = [
        ("c1", "engine"),
        ("c2", "wind"),
        ("c3", "helicopter"),
        ("c4", "drone"),
        ("c5", "gunshot"),
        ("c6", "siren"),
        ("c7", "artillery"),
    ]
    spk_sp, clip_sp = build_disjoint_splits(
        speakers=speakers,
        noise_clips=clips,
        unseen_noise_classes=("siren", "artillery"),
        seed=42,
    )
    assert clip_sp["c6"] == "unseen_test"
    assert clip_sp["c7"] == "unseen_test"

    rows = [
        ManifestRow("a.wav", "engine", "stationary", "c1", 5.0, "spk_0", "r0", spk_sp["spk_0"]),
        ManifestRow("b.wav", "siren", "non_stationary", "c6", 5.0, "spk_1", "r0", "unseen_test"),
    ]
    # Ensure no leakage when speakers/clips are disjoint
    if spk_sp["spk_0"] != "unseen_test":
        check_no_leakage(rows)

    csv_path = write_manifest(rows, tmp_path / "manifest.csv")
    loaded = read_manifest(csv_path)
    assert len(loaded) == 2

    # Inject speaker leakage -> must fail
    leaked = [
        ManifestRow("a.wav", "engine", "stationary", "c1", 5.0, "spk_0", "r0", "train"),
        ManifestRow("b.wav", "wind", "stationary", "c2", 5.0, "spk_0", "r0", "test"),
    ]
    with pytest.raises(ValueError, match="leakage"):
        check_no_leakage(leaked)


def test_on_the_fly_dataset() -> None:
    rng = np.random.default_rng(7)
    speech = [SpeechItem(speaker_id="s1", audio=rng.standard_normal(16000 * 4).astype(np.float32))]
    noise = [
        NoiseItem(clip_id="n1", noise_class="engine", audio=rng.standard_normal(16000 * 2).astype(np.float32))
    ]
    ds = OnTheFlyMixDataset(speech_items=speech, noise_items=noise, segment_sec=4.0, length=4)
    assert len(ds) == 4
    item = ds[0]
    assert item["noisy"].shape == (64000,)
    assert item["clean"].shape == (64000,)
    assert item["reference"].shape == (64000,)
