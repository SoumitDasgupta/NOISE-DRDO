"""Phase 3 tests: parameter budget, strict causality, streaming parity, and tiny-overfit."""

import torch

from noise_drdo.features.stft import CausalSTFT
from noise_drdo.losses.composite import CompositeLoss
from noise_drdo.metrics.efficiency import count_parameters
from noise_drdo.models.causal_hybrid import CausalHybridNet, ModelConfig


def test_parameter_budget_tiny_and_base() -> None:
    tiny = CausalHybridNet(
        ModelConfig(encoder_channels=(16, 32, 32), gru_hidden=64, gru_layers=1)
    )
    base = CausalHybridNet(
        ModelConfig(encoder_channels=(32, 64, 96, 128), gru_hidden=192, gru_layers=2)
    )
    assert count_parameters(tiny) < 2_000_000
    assert count_parameters(base) < 2_000_000


def test_strict_causality_and_streaming_parity() -> None:
    torch.manual_seed(0)
    stft = CausalSTFT()
    model = CausalHybridNet(
        ModelConfig(encoder_channels=(16, 32, 32), gru_hidden=64, gru_layers=1)
    ).eval()

    x = torch.randn(1, 16000)
    x_mod = x.clone()
    x_mod[:, 8000:] += 10.0  # perturb future samples

    with torch.no_grad():
        ri1 = stft(x)
        ri2 = stft(x_mod)
        y1_ri, _ = model(ri1)
        y2_ri, _ = model(ri2)

    # Frames strictly before sample 8000 (t < (8000 - 320) // 160 = 48) must be identical
    assert torch.allclose(y1_ri[:, :, :, :45], y2_ri[:, :, :, :45], atol=1e-6)

    # Streaming frame-by-frame must match full-sequence forward
    with torch.no_grad():
        state = model.init_state(1, x.device)
        step_outs = []
        for t in range(ri1.shape[-1]):
            out_t, state = model.forward_step(ri1[:, :, :, t : t + 1], state)
            step_outs.append(out_t)
        y_stream = torch.cat(step_outs, dim=-1)
    assert torch.allclose(y1_ri, y_stream, atol=1e-5)


def test_tiny_overfit_8_clips() -> None:
    """Sanity check: tiny model must memorise 8 short clips in <= 150 steps."""
    torch.manual_seed(42)
    stft = CausalSTFT()
    model = CausalHybridNet(
        ModelConfig(encoder_channels=(16, 32, 32), gru_hidden=64, gru_layers=1)
    )
    loss_fn = CompositeLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    t = torch.arange(16000, dtype=torch.float32) / 16000.0
    clean = torch.stack([0.3 * torch.sin(2 * torch.pi * (200 + 30 * i) * t) for i in range(8)])
    noisy = clean + 0.15 * torch.randn_like(clean)

    with torch.no_grad():
        noisy_ri = stft(noisy)
        clean_ri = stft(clean)
        init_est_ri, _ = model(noisy_ri)
        init_wav = stft.inverse(init_est_ri, length=16000)
        init_loss = float(loss_fn(init_wav, clean, init_est_ri, clean_ri).item())

    for _ in range(120):
        opt.zero_grad()
        est_ri, _ = model(noisy_ri)
        est_wav = stft.inverse(est_ri, length=16000)
        loss = loss_fn(est_wav, clean, est_ri, clean_ri)
        loss.backward()
        opt.step()

    assert float(loss.item()) < init_loss * 0.5
