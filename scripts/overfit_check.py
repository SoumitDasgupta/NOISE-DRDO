"""Overfit sanity check: train tiny model on 8 mixtures for 300 steps."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from noise_drdo.data.dataset import NoiseItem, OnTheFlyMixDataset, SpeechItem
from noise_drdo.data.loaders import load_noise_items, load_speech_items
from noise_drdo.features.stft import CausalSTFT
from noise_drdo.losses.composite import CompositeLoss
from noise_drdo.metrics.snr import si_snr_improvement_db
from noise_drdo.models.causal_hybrid import CausalHybridNet, ModelConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Overfit tiny model on 8 mixtures for 300 steps.")
    parser.add_argument("--speech-manifest", type=Path, default=Path("data/manifests/speech.csv"))
    parser.add_argument("--noise-manifest", type=Path, default=Path("data/manifests/noise.csv"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.synthetic or not args.speech_manifest.exists():
        rng = np.random.default_rng(42)
        t = np.arange(16000 * 2, dtype=np.float32) / 16000.0
        sp = [SpeechItem(f"s{i}", audio=(0.3 * np.sin(2 * np.pi * (200 + 30 * i) * t)).astype(np.float32)) for i in range(8)]
        ns = [NoiseItem(f"n{i}", "engine", audio=(0.15 * rng.standard_normal(len(t))).astype(np.float32)) for i in range(4)]
        ds = OnTheFlyMixDataset(sp, ns, segment_sec=2.0, length=8, seed=42)
    else:
        sp = load_speech_items(args.speech_manifest, "train")[:8]
        ns = load_noise_items(args.noise_manifest, "train")[:8]
        ds = OnTheFlyMixDataset(sp, ns, segment_sec=2.0, length=8, seed=42)

    noisy = torch.stack([ds[i]["noisy"] for i in range(8)]).to(device)
    clean = torch.stack([ds[i]["clean"] for i in range(8)]).to(device)

    stft = CausalSTFT().to(device)
    model = CausalHybridNet(
        ModelConfig(encoder_channels=(16, 32, 32), gru_hidden=64, gru_layers=1)
    ).to(device)
    loss_fn = CompositeLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    with torch.no_grad():
        noisy_ri = stft(noisy)
        clean_ri = stft(clean)

    for step in range(1, args.steps + 1):
        opt.zero_grad()
        est_ri, _ = model(noisy_ri)
        est_wav = stft.inverse(est_ri, length=noisy.shape[-1])
        loss = loss_fn(est_wav, clean, est_ri, clean_ri)
        loss.backward()
        opt.step()
        if step in (1, 100, 200, args.steps):
            print(f"Step {step:03d} | loss={loss.item():.4f}")

    with torch.no_grad():
        est_ri, _ = model(noisy_ri)
        est_wav = stft.inverse(est_ri, length=noisy.shape[-1])
        imps = [
            si_snr_improvement_db(est_wav[i].cpu().numpy(), noisy[i].cpu().numpy(), clean[i].cpu().numpy())
            for i in range(8)
        ]
    mean_imp = float(np.mean(imps))
    print(f"Mean SI-SNR improvement after {args.steps} steps: {mean_imp:+.2f} dB")
    assert mean_imp > 0.0, f"Expected positive SI-SNR improvement, got {mean_imp:.2f} dB"


if __name__ == "__main__":
    main()

