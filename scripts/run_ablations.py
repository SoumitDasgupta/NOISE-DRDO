"""Ablation runner: sub-band vs full-band, perceptual loss, and hybrid DSP stages."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from noise_drdo.features.stft import CausalSTFT
from noise_drdo.losses.composite import CompositeLoss
from noise_drdo.metrics.efficiency import count_parameters
from noise_drdo.metrics.snr import si_snr_improvement_db
from noise_drdo.models.causal_hybrid import CausalHybridNet, ModelConfig


def _quick_train_eval(use_subband: bool, perceptual_weight: float, steps: int = 40) -> dict[str, float]:
    torch.manual_seed(42)
    stft = CausalSTFT()
    model = CausalHybridNet(
        ModelConfig(
            encoder_channels=(16, 32, 32),
            gru_hidden=64,
            gru_layers=1,
            use_subband=use_subband,
        )
    )
    loss_fn = CompositeLoss(perceptual_freq_weight=perceptual_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    t = torch.arange(16000, dtype=torch.float32) / 16000.0
    clean = torch.stack([0.3 * torch.sin(2 * torch.pi * (220 + 40 * i) * t) for i in range(4)])
    noisy = clean + 0.15 * torch.randn_like(clean)
    noisy_ri = stft(noisy)
    clean_ri = stft(clean)

    for _ in range(steps):
        opt.zero_grad()
        est_ri, _ = model(noisy_ri)
        est_wav = stft.inverse(est_ri, length=16000)
        loss = loss_fn(est_wav, clean, est_ri, clean_ri)
        loss.backward()
        opt.step()

    with torch.no_grad():
        est_ri, _ = model(noisy_ri)
        est_wav = stft.inverse(est_ri, length=16000)
        sisnr_imp = float(
            np.mean(
                [
                    si_snr_improvement_db(est_wav[i].numpy(), noisy[i].numpy(), clean[i].numpy())
                    for i in range(4)
                ]
            )
        )
    return {"params": float(count_parameters(model)), "sisnr_imp_db": round(sisnr_imp, 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quick architecture/loss ablations.")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/ablations.csv"))
    args = parser.parse_args()

    configs = [
        ("fullband_plus_subband_perceptual", True, 0.1),
        ("fullband_only_perceptual", False, 0.1),
        ("fullband_plus_subband_no_perceptual", True, 0.0),
    ]
    rows = []
    for name, sub, pw in configs:
        res = _quick_train_eval(sub, pw)
        rows.append({"ablation": name, "use_subband": sub, "perceptual_weight": pw, **res})

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved ablations to {args.out_csv}")


if __name__ == "__main__":
    main()

