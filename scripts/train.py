"""CLI entry point for training CausalHybridNet."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml
from torch.utils.data import DataLoader

from noise_drdo.data.dataset import NoiseItem, OnTheFlyMixDataset, SpeechItem
from noise_drdo.features.stft import CausalSTFT
from noise_drdo.losses.composite import CompositeLoss
from noise_drdo.models.causal_hybrid import CausalHybridNet, ModelConfig
from noise_drdo.models.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CausalHybridNet.")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_base.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    m_cfg_raw = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))["model"]
    t_cfg_raw = yaml.safe_load(args.train_config.read_text(encoding="utf-8"))
    tr = t_cfg_raw["train"]
    ls = t_cfg_raw["loss"]

    m_cfg = ModelConfig(
        in_channels=m_cfg_raw["in_channels"],
        encoder_channels=tuple(m_cfg_raw["encoder_channels"]),
        gru_hidden=m_cfg_raw["gru_hidden"],
        gru_layers=m_cfg_raw["gru_layers"],
        use_subband=m_cfg_raw["use_subband"],
        mask_floor_db=m_cfg_raw["mask_floor_db"],
    )
    model = CausalHybridNet(m_cfg)
    stft = CausalSTFT()
    criterion = CompositeLoss(**ls)

    # Placeholder synthetic dataset if real speech/noise folders are not yet configured
    rng = np.random.default_rng(args.seed)
    sr = 16000
    speech = [SpeechItem(f"s{i}", audio=0.2 * rng.standard_normal(sr * 4).astype(np.float32)) for i in range(16)]
    noise = [NoiseItem(f"n{i}", "engine", audio=0.1 * rng.standard_normal(sr * 4).astype(np.float32)) for i in range(8)]
    train_ds = OnTheFlyMixDataset(speech[:12], noise[:6], segment_sec=tr["segment_sec"], seed=args.seed)
    val_ds = OnTheFlyMixDataset(speech[12:], noise[6:], segment_sec=tr["segment_sec"], seed=args.seed + 100)

    bs = args.batch_size or tr["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)

    res = train_model(
        model=model,
        stft=stft,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs or tr["epochs"],
        lr=tr["lr"],
        grad_clip=tr["grad_clip_norm"],
        use_amp=tr["amp_fp16"],
        patience=tr["early_stopping_patience"],
        checkpoint_dir=Path(tr["checkpoint_dir"]),
        log_dir=Path(tr["log_dir"]),
        resume_path=args.resume,
        seed=args.seed,
    )
    print(f"Training finished. Best val SI-SNR: {res['best_val_sisnr_db']:.2f} dB")


if __name__ == "__main__":
    main()

