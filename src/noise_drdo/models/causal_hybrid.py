"""Causal hybrid full-band + sub-band DCCRN-style speech enhancement model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for CausalHybridNet."""

    in_channels: int = 2
    encoder_channels: tuple[int, ...] = (32, 64, 96, 128)
    gru_hidden: int = 192
    gru_layers: int = 2
    n_freq_bins: int = 257
    sample_rate: int = 16000
    use_subband: bool = True
    mask_floor_db: float = -30.0


class _FrameNorm2d(nn.Module):
    """Per-frame normalization over (C, F) so streaming and batch forward match exactly."""

    def __init__(self, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(1, 2), keepdim=True)
        var = x.var(dim=(1, 2), unbiased=False, keepdim=True)
        return ((x - mean) / torch.sqrt(var + self.eps)) * self.weight + self.bias


class _ConvBlock(nn.Module):
    """Frequency-only 2D conv block (causal in time by construction, k_t=1)."""

    def __init__(self, in_ch: int, out_ch: int, stride_f: int = 2) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=(3, 1),
            stride=(stride_f, 1),
            padding=(1, 0),
        )
        self.norm = _FrameNorm2d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _DeconvBlock(nn.Module):
    """Frequency-only transposed 2D conv block with skip connection."""

    def __init__(self, in_ch: int, out_ch: int, stride_f: int = 2) -> None:
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_ch,
            out_ch,
            kernel_size=(3, 1),
            stride=(stride_f, 1),
            padding=(1, 0),
        )
        self.norm = _FrameNorm2d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, target_f: int) -> torch.Tensor:
        y = self.deconv(x)
        if y.shape[2] != target_f:
            y = nn.functional.interpolate(y, size=(target_f, y.shape[3]), mode="nearest")
        return self.act(self.norm(y))


class CausalHybridNet(nn.Module):
    """Causal full-band + sub-band complex-masking network with stateful GRU."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.mask_floor = 10.0 ** (cfg.mask_floor_db / 20.0)

        # Full-band encoder
        chs = [cfg.in_channels, *cfg.encoder_channels]
        self.encoders = nn.ModuleList(
            [_ConvBlock(chs[i], chs[i + 1], stride_f=2) for i in range(len(cfg.encoder_channels))]
        )

        # Compute bottleneck frequency dimension
        f_dim = cfg.n_freq_bins
        self._enc_freqs: list[int] = [f_dim]
        for _ in cfg.encoder_channels:
            f_dim = (f_dim + 2 * 1 - 3) // 2 + 1
            self._enc_freqs.append(f_dim)

        bottleneck_dim = cfg.encoder_channels[-1] * f_dim
        self.gru_in = nn.Linear(bottleneck_dim, cfg.gru_hidden)
        self.gru = nn.GRU(
            input_size=cfg.gru_hidden,
            hidden_size=cfg.gru_hidden,
            num_layers=cfg.gru_layers,
            batch_first=True,
        )
        self.gru_out = nn.Linear(cfg.gru_hidden, bottleneck_dim)

        # Full-band decoder with skip connections
        rev_chs = list(reversed(cfg.encoder_channels))
        self.decoders = nn.ModuleList()
        for i in range(len(rev_chs)):
            in_c = rev_chs[i] * 2 if i > 0 else rev_chs[i]
            out_c = rev_chs[i + 1] if i + 1 < len(rev_chs) else cfg.encoder_channels[0]
            self.decoders.append(_DeconvBlock(in_c, out_c, stride_f=2))

        self.full_head = nn.Conv2d(cfg.encoder_channels[0], 2, kernel_size=1)

        # Optional sub-band path (0-1 kHz, 1-4 kHz, 4-8 kHz)
        if cfg.use_subband:
            nyq = cfg.sample_rate / 2.0
            b1 = int(round((1000.0 / nyq) * (cfg.n_freq_bins - 1)))
            b2 = int(round((4000.0 / nyq) * (cfg.n_freq_bins - 1)))
            self.band_slices = [(0, b1), (b1, b2), (b2, cfg.n_freq_bins)]
            self.subband_nets = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(cfg.in_channels, 16, kernel_size=(3, 1), padding=(1, 0)),
                        nn.SiLU(),
                        nn.Conv2d(16, 2, kernel_size=1),
                    )
                    for _ in self.band_slices
                ]
            )
            self.fuse = nn.Conv2d(4, 2, kernel_size=1)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Return zero-initialized GRU hidden state (num_layers, B, gru_hidden)."""
        return torch.zeros(
            self.cfg.gru_layers, batch_size, self.cfg.gru_hidden, device=device
        )

    def _apply_complex_mask(self, noisy_ri: torch.Tensor, mask_ri: torch.Tensor) -> torch.Tensor:
        """Apply bounded complex mask with -30 dB magnitude floor."""
        mr, mi = torch.tanh(mask_ri[:, 0]), torch.tanh(mask_ri[:, 1])
        mag = torch.sqrt(mr**2 + mi**2 + 1e-8)
        scale = torch.clamp(mag, min=self.mask_floor) / (mag + 1e-8)
        mr, mi = mr * scale, mi * scale

        xr, xi = noisy_ri[:, 0], noisy_ri[:, 1]
        yr = xr * mr - xi * mi
        yi = xr * mi + xi * mr
        return torch.stack([yr, yi], dim=1)

    def forward(
        self,
        noisy_ri: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on (B, 2, F, T) -> (enhanced_ri, new_state)."""
        b, _, _, t = noisy_ri.shape
        if state is None:
            state = self.init_state(b, noisy_ri.device)

        skips: list[torch.Tensor] = []
        h = noisy_ri
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)

        # (B, C, F', T) -> (B, T, C*F')
        b_size, c_dim, f_dim, t_dim = h.shape
        seq = h.permute(0, 3, 1, 2).reshape(b_size, t_dim, c_dim * f_dim)
        seq = torch.relu(self.gru_in(seq))
        seq, new_state = self.gru(seq, state)
        seq = self.gru_out(seq)
        h = seq.reshape(b_size, t_dim, c_dim, f_dim).permute(0, 2, 3, 1)

        for i, dec in enumerate(self.decoders):
            if i > 0:
                skip = skips[-(i + 1)]
                h = torch.cat([h, skip], dim=1)
            target_f = self._enc_freqs[-(i + 2)]
            h = dec(h, target_f=target_f)

        mask_full = self.full_head(h)

        if self.cfg.use_subband:
            sub_parts = []
            for (f0, f1), net in zip(self.band_slices, self.subband_nets):
                sub_parts.append(net(noisy_ri[:, :, f0:f1, :]))
            mask_sub = torch.cat(sub_parts, dim=2)
            mask_ri = self.fuse(torch.cat([mask_full, mask_sub], dim=1))
        else:
            mask_ri = mask_full

        enhanced_ri = self._apply_complex_mask(noisy_ri, mask_ri)
        return enhanced_ri, new_state

    def forward_step(
        self,
        frame_ri: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Streaming single-frame forward: (B, 2, F, 1) + state -> (B, 2, F, 1) + new_state."""
        return self.forward(frame_ri, state)
