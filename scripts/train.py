"""CLI entry point for training CausalHybridNet on real manifests (or --synthetic)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from noise_drdo.data.dataset import NoiseItem, OnTheFlyMixDataset, SpeechItem
from noise_drdo.data.loaders import load_noise_items, load_speech_items
from noise_drdo.features.stft import CausalSTFT
from noise_drdo.losses.composite import CompositeLoss
from noise_drdo.models.causal_hybrid import CausalHybridNet, ModelConfig
from noise_drdo.models.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CausalHybridNet.")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_base.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--speech-manifest", type=Path, default=Path("data/manifests/speech.csv"))
    parser.add_argument("--noise-manifest", type=Path, default=Path("data/manifests/noise.csv"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic audio for tests only.")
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

    if args.synthetic:
        rng = np.random.default_rng(args.seed)
        sr = 16000
        sp_tr = [SpeechItem(f"s{i}", audio=0.2 * rng.standard_normal(sr * 4).astype(np.float32)) for i in range(12)]
        sp_va = [SpeechItem(f"v{i}", audio=0.2 * rng.standard_normal(sr * 4).astype(np.float32)) for i in range(4)]
        ns_tr = [NoiseItem(f"n{i}", "engine", audio=0.1 * rng.standard_normal(sr * 4).astype(np.float32)) for i in range(6)]
        ns_va = [NoiseItem(f"nv{i}", "engine", audio=0.1 * rng.standard_normal(sr * 4).astype(np.float32)) for i in range(2)]
        samples_per_epoch = 16
    else:
        sp_tr = load_speech_items(args.speech_manifest, "train")
        sp_va = load_speech_items(args.speech_manifest, "val")
        ns_tr = load_noise_items(args.noise_manifest, "train")
        ns_va = load_noise_items(args.noise_manifest, "val")
        samples_per_epoch = int(tr.get("samples_per_epoch", 5000))

    train_ds = OnTheFlyMixDataset(
        sp_tr, ns_tr, segment_sec=tr["segment_sec"], seed=args.seed, length=samples_per_epoch
    )
    val_ds = OnTheFlyMixDataset(
        sp_va, ns_va, segment_sec=tr["segment_sec"], seed=args.seed + 100, length=min(500, len(sp_va))
    )

    bs = args.batch_size or tr["batch_size"]
    nw = args.num_workers if args.num_workers is not None else int(tr.get("num_workers", 4))
    pm = bool(tr.get("pin_memory", True)) and torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pm)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pm)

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
