"""Training loop with AdamW, cosine decay, FP16 AMP, early stopping, and checkpointing."""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader

from noise_drdo.features.stft import CausalSTFT
from noise_drdo.losses.composite import CompositeLoss, si_snr_loss
from noise_drdo.models.causal_hybrid import CausalHybridNet


def _git_hash() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def train_model(
    model: CausalHybridNet,
    stft: CausalSTFT,
    criterion: CompositeLoss,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = 80,
    lr: float = 1e-3,
    grad_clip: float = 5.0,
    use_amp: bool = True,
    patience: int = 10,
    checkpoint_dir: Path = Path("checkpoints"),
    log_dir: Path = Path("runs"),
    resume_path: Optional[Path] = None,
    seed: int = 42,
) -> dict[str, float]:
    """Train CausalHybridNet and return best validation metrics."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    stft = stft.to(device)
    criterion = criterion.to(device)

    amp_enabled = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    start_epoch = 0
    best_val_sisnr = float("-inf")
    no_improve = 0

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_sisnr = float(ckpt.get("best_val_sisnr", float("-inf")))
        no_improve = int(ckpt.get("no_improve", 0))

    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(log_dir))
    except Exception:
        writer = None

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_csv = checkpoint_dir / "train_log.csv"
    git_sha = _git_hash()

    for epoch in range(start_epoch, epochs):
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(epoch)

        model.train()
        train_loss_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            noisy = batch["noisy"].to(device)
            clean = batch["clean"].to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                noisy_ri = stft(noisy)
                clean_ri = stft(clean)
                est_ri, _ = model(noisy_ri)
                est_wav = stft.inverse(est_ri, length=noisy.shape[-1])
                loss = criterion(est_wav, clean, est_ri, clean_ri)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_train_loss = train_loss_sum / max(1, n_batches)

        val_sisnr = -avg_train_loss
        noisy_sisnr = 0.0
        if val_loader is not None:
            model.eval()
            val_sisnr_sum = 0.0
            noisy_sisnr_sum = 0.0
            v_batches = 0
            with torch.no_grad():
                for batch in val_loader:
                    noisy = batch["noisy"].to(device)
                    clean = batch["clean"].to(device)
                    noisy_ri = stft(noisy)
                    est_ri, _ = model(noisy_ri)
                    est_wav = stft.inverse(est_ri, length=noisy.shape[-1])
                    val_sisnr_sum += float(-si_snr_loss(est_wav, clean).item())
                    noisy_sisnr_sum += float(-si_snr_loss(noisy, clean).item())
                    v_batches += 1
            val_sisnr = val_sisnr_sum / max(1, v_batches)
            noisy_sisnr = noisy_sisnr_sum / max(1, v_batches)

        sisnr_imp = val_sisnr - noisy_sisnr
        print(
            f"Epoch {epoch:03d} | loss={avg_train_loss:.4f} | "
            f"noisy_sisnr={noisy_sisnr:.2f} dB | val_sisnr={val_sisnr:.2f} dB | "
            f"imp={sisnr_imp:+.2f} dB"
        )

        if writer is not None:
            writer.add_scalar("loss/train", avg_train_loss, epoch)
            writer.add_scalar("metrics/noisy_sisnr_db", noisy_sisnr, epoch)
            writer.add_scalar("metrics/val_sisnr_db", val_sisnr, epoch)
            writer.add_scalar("metrics/val_sisnr_imp_db", sisnr_imp, epoch)

        write_header = not log_csv.exists()
        with log_csv.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if write_header:
                w.writerow(["epoch", "seed", "git_hash", "train_loss", "noisy_sisnr_db", "val_sisnr_db", "sisnr_imp_db"])
            w.writerow([epoch, seed, git_sha, round(avg_train_loss, 5), round(noisy_sisnr, 4), round(val_sisnr, 4), round(sisnr_imp, 4)])

        if val_sisnr > best_val_sisnr:
            best_val_sisnr = val_sisnr
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_val_sisnr": best_val_sisnr,
                    "no_improve": no_improve,
                },
                checkpoint_dir / "best.pt",
            )
        else:
            no_improve += 1

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_val_sisnr": best_val_sisnr,
                "no_improve": no_improve,
            },
            checkpoint_dir / "last.pt",
        )
        if no_improve >= patience:
            break

    if writer is not None:
        writer.close()

    return {"best_val_sisnr_db": best_val_sisnr}

