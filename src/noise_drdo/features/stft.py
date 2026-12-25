"""Causal STFT and overlap-add iSTFT feature extraction."""

from __future__ import annotations

import torch
import torch.nn as nn


class CausalSTFT(nn.Module):
    """Causal STFT/iSTFT using center=False (no future look-ahead)."""

    def __init__(
        self,
        win_length: int = 320,
        hop_length: int = 160,
        n_fft: int = 512,
    ) -> None:
        super().__init__()
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert (B, N) waveform to (B, 2, F, T) real/imag tensor."""
        frames = waveform.unfold(dimension=-1, size=self.win_length, step=self.hop_length)
        win = self.window.to(waveform.device).view(1, 1, self.win_length)
        spec = torch.fft.rfft(frames * win, n=self.n_fft, dim=-1).transpose(1, 2)  # (B, F, T)
        return torch.stack([spec.real, spec.imag], dim=1)

    def inverse(self, ri: torch.Tensor, length: int | None = None) -> torch.Tensor:
        """Convert (B, 2, F, T) real/imag tensor back to (B, N) waveform via causal OLA."""
        spec = torch.complex(ri[:, 0], ri[:, 1])  # (B, F, T)
        frames = torch.fft.irfft(spec, n=self.n_fft, dim=1)[:, : self.win_length, :]  # (B, W, T)
        win = self.window.to(ri.device).view(1, self.win_length, 1)
        frames = frames * win

        b, _, t_frames = frames.shape
        out_len = (t_frames - 1) * self.hop_length + self.win_length
        wav = torch.nn.functional.fold(
            frames,
            output_size=(1, out_len),
            kernel_size=(1, self.win_length),
            stride=(1, self.hop_length),
        ).squeeze(1).squeeze(1)

        ones = win.expand(b, self.win_length, t_frames) * win
        norm = torch.nn.functional.fold(
            ones,
            output_size=(1, out_len),
            kernel_size=(1, self.win_length),
            stride=(1, self.hop_length),
        ).squeeze(1).squeeze(1)
        wav = wav / torch.clamp(norm, min=1e-8)

        if length is not None:
            if wav.shape[-1] >= length:
                wav = wav[:, :length]
            else:
                wav = torch.nn.functional.pad(wav, (0, length - wav.shape[-1]))
        return wav
