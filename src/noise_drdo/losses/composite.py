"""Composite training loss: SI-SNR + compressed complex L1 + multi-res STFT + perceptual."""

from __future__ import annotations

import torch
import torch.nn as nn


def si_snr_loss(estimate: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Negative Scale-Invariant SNR (dB) averaged over batch."""
    est = estimate - estimate.mean(dim=-1, keepdim=True)
    ref = target - target.mean(dim=-1, keepdim=True)
    dot = torch.sum(est * ref, dim=-1, keepdim=True)
    ref_energy = torch.sum(ref**2, dim=-1, keepdim=True) + eps
    s_target = (dot / ref_energy) * ref
    e_noise = est - s_target
    ratio = (torch.sum(s_target**2, dim=-1) + eps) / (torch.sum(e_noise**2, dim=-1) + eps)
    return -10.0 * torch.log10(ratio).mean()


def compressed_complex_l1_loss(
    est_ri: torch.Tensor,
    clean_ri: torch.Tensor,
    power: float = 0.3,
    eps: float = 1e-8,
) -> torch.Tensor:
    """L1 loss on power-compressed complex spectra."""
    est_mag = torch.sqrt(est_ri[:, 0] ** 2 + est_ri[:, 1] ** 2 + eps)
    clean_mag = torch.sqrt(clean_ri[:, 0] ** 2 + clean_ri[:, 1] ** 2 + eps)

    est_comp = est_ri * (est_mag.unsqueeze(1) ** (power - 1.0))
    clean_comp = clean_ri * (clean_mag.unsqueeze(1) ** (power - 1.0))
    return nn.functional.l1_loss(est_comp, clean_comp)


def multi_resolution_stft_loss(
    estimate: torch.Tensor,
    target: torch.Tensor,
    fft_sizes: tuple[int, ...] = (256, 512, 1024),
) -> torch.Tensor:
    """Multi-resolution STFT magnitude L1 + spectral convergence loss."""
    total = estimate.new_tensor(0.0)
    for n_fft in fft_sizes:
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=estimate.device)
        est_s = torch.stft(estimate, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        ref_s = torch.stft(target, n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
        est_m = torch.abs(est_s)
        ref_m = torch.abs(ref_s)
        sc = torch.norm(ref_m - est_m, p="fro") / (torch.norm(ref_m, p="fro") + 1e-8)
        mag_l1 = nn.functional.l1_loss(torch.log1p(est_m), torch.log1p(ref_m))
        total = total + sc + mag_l1
    return total / len(fft_sizes)


def perceptual_freq_weighted_loss(
    est_ri: torch.Tensor,
    clean_ri: torch.Tensor,
    sample_rate: int = 16000,
) -> torch.Tensor:
    """Simple A-weighting-inspired frequency-weighted magnitude L1 (emphasizes 1-4 kHz)."""
    n_bins = est_ri.shape[2]
    freqs = torch.linspace(0.0, sample_rate / 2.0, n_bins, device=est_ri.device)
    weights = 1.0 + 0.5 * torch.exp(-0.5 * ((freqs - 2500.0) / 1500.0) ** 2)
    weights = weights.view(1, n_bins, 1)

    est_mag = torch.sqrt(est_ri[:, 0] ** 2 + est_ri[:, 1] ** 2 + 1e-8)
    clean_mag = torch.sqrt(clean_ri[:, 0] ** 2 + clean_ri[:, 1] ** 2 + 1e-8)
    return torch.mean(weights * torch.abs(est_mag - clean_mag))


class CompositeLoss(nn.Module):
    """Weighted combination of waveform, complex spectral, MR-STFT, and perceptual losses."""

    def __init__(
        self,
        si_snr_weight: float = 1.0,
        compressed_complex_l1_weight: float = 0.5,
        compression_power: float = 0.3,
        mr_stft_weight: float = 0.5,
        perceptual_freq_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.w_sisnr = si_snr_weight
        self.w_comp = compressed_complex_l1_weight
        self.power = compression_power
        self.w_mr = mr_stft_weight
        self.w_perc = perceptual_freq_weight

    def forward(
        self,
        est_wav: torch.Tensor,
        clean_wav: torch.Tensor,
        est_ri: torch.Tensor,
        clean_ri: torch.Tensor,
    ) -> torch.Tensor:
        loss = est_wav.new_tensor(0.0)
        if self.w_sisnr > 0:
            loss = loss + self.w_sisnr * si_snr_loss(est_wav, clean_wav)
        if self.w_comp > 0:
            loss = loss + self.w_comp * compressed_complex_l1_loss(est_ri, clean_ri, self.power)
        if self.w_mr > 0:
            loss = loss + self.w_mr * multi_resolution_stft_loss(est_wav, clean_wav)
        if self.w_perc > 0:
            loss = loss + self.w_perc * perceptual_freq_weighted_loss(est_ri, clean_ri)
        return loss

