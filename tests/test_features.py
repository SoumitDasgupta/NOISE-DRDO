"""Phase 3 tests: CausalSTFT reconstruction."""

import torch

from noise_drdo.features.stft import CausalSTFT


def test_causal_stft_roundtrip() -> None:
    stft = CausalSTFT(win_length=320, hop_length=160, n_fft=512)
    x = torch.randn(2, 16000)
    ri = stft(x)
    assert ri.shape[0] == 2 and ri.shape[1] == 2 and ri.shape[2] == 257
    y = stft.inverse(ri, length=16000)
    assert y.shape == x.shape
    # Interior region (covered by full overlap-add frames) reconstructs accurately
    assert torch.allclose(x[:, 320:15360], y[:, 320:15360], atol=1e-4)
