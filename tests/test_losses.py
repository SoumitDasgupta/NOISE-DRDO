"""Phase 3 tests: composite loss finiteness and gradient flow."""

import torch

from noise_drdo.features.stft import CausalSTFT
from noise_drdo.losses.composite import CompositeLoss


def test_composite_loss_backward() -> None:
    stft = CausalSTFT()
    loss_fn = CompositeLoss()
    clean = torch.randn(2, 16000)
    est = (clean + 0.1 * torch.randn_like(clean)).requires_grad_(True)
    est_ri = stft(est)
    clean_ri = stft(clean)
    loss = loss_fn(est, clean, est_ri, clean_ri)
    assert torch.isfinite(loss)
    loss.backward()
    assert est.grad is not None and torch.isfinite(est.grad).all()
