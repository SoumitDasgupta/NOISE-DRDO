"""Generate 50 sample noisy/clean/reference mixtures and a verified manifest CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from noise_drdo.data.manifest import (
    ManifestRow,
    build_disjoint_splits,
    check_no_leakage,
    write_manifest,
)
from noise_drdo.data.mixer import mix_utterance
from noise_drdo.data.taxonomy import CLASS_TO_CATEGORY, get_noise_category, is_impulsive


def _synth_speech(sr: int, duration_s: float, rng: np.random.Generator) -> np.ndarray:
    """Create a speech-like harmonic + modulated signal for offline listening tests."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float32) / sr
    f0 = float(rng.uniform(110.0, 220.0))
    sig = sum((1.0 / k) * np.sin(2 * np.pi * k * f0 * t) for k in range(1, 6))
    env = 0.5 * (1.0 + np.sin(2 * np.pi * rng.uniform(2.0, 4.0) * t))
    return (0.2 * sig * env).astype(np.float32)


def _synth_noise(sr: int, duration_s: float, n_cls: str, rng: np.random.Generator) -> np.ndarray:
    """Create a class-appropriate synthetic noise clip for offline testing."""
    n = int(sr * duration_s)
    if is_impulsive(n_cls):
        clip = np.zeros(int(sr * 0.4), dtype=np.float32)
        t = np.arange(len(clip), dtype=np.float32) / sr
        clip += rng.standard_normal(len(clip)).astype(np.float32) * np.exp(-25.0 * t)
        return clip
    return (0.15 * rng.standard_normal(n)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 50 sample mixtures for listening.")
    parser.add_argument("--count", type=int, default=50, help="Number of mixtures to generate.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/mixtures/sample_50"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/sample_50.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    sr = 16000
    classes = sorted(CLASS_TO_CATEGORY.keys())
    speakers = [f"spk_{i:02d}" for i in range(10)]
    noise_clips = [(f"nclip_{i:02d}", classes[i % len(classes)]) for i in range(24)]

    spk_splits, clip_splits = build_disjoint_splits(
        speakers=speakers,
        noise_clips=noise_clips,
        unseen_noise_classes=("siren", "artillery"),
        seed=args.seed,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[ManifestRow] = []

    for i in range(args.count):
        # Pair speakers and clips from the same split so there is zero leakage
        clip_id, n_cls = noise_clips[i % len(noise_clips)]
        split = clip_splits[clip_id]
        if split == "unseen_test":
            spk = f"spk_unseen_{i % 2:02d}"
        else:
            eligible_spks = [s for s, sp in spk_splits.items() if sp == split]
            spk = eligible_spks[i % len(eligible_spks)]

        dur = float(rng.uniform(3.0, 6.0))
        snr_db = float(rng.uniform(-5.0, 20.0))
        clean = _synth_speech(sr, dur, rng)
        noise = _synth_noise(sr, dur, n_cls, rng)

        mixed = mix_utterance(
            clean=clean,
            noise_primary=noise,
            snr_db=snr_db,
            rng=rng,
            is_impulsive_noise=is_impulsive(n_cls),
            sample_rate=sr,
        )

        stem = f"mix_{i:03d}_{n_cls}_{snr_db:+.1f}dB"
        noisy_path = args.out_dir / f"{stem}_noisy.wav"
        clean_path = args.out_dir / f"{stem}_clean.wav"
        ref_path = args.out_dir / f"{stem}_ref.wav"
        sf.write(noisy_path, mixed["noisy"], sr)
        sf.write(clean_path, mixed["clean"], sr)
        sf.write(ref_path, mixed["reference"], sr)

        rows.append(
            ManifestRow(
                file_path=str(noisy_path),
                noise_class=n_cls,
                noise_category=get_noise_category(n_cls),
                noise_clip_id=clip_id,
                snr_db=round(snr_db, 2),
                speaker_id=spk,
                room="sim_rir",
                split=split,
            )
        )

    check_no_leakage(rows)
    write_manifest(rows, args.manifest)
    print(f"Generated {len(rows)} mixtures in {args.out_dir} and manifest {args.manifest} (0 leakage).")


if __name__ == "__main__":
    main()

