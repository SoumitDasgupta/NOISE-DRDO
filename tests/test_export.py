"""Phase 5 tests: stateful ONNX export parity with PyTorch and CPU benchmark."""

from pathlib import Path

import numpy as np
import torch

from noise_drdo.export.benchmark import benchmark_onnx
from noise_drdo.export.onnx_export import export_stateful_onnx
from noise_drdo.models.causal_hybrid import CausalHybridNet, ModelConfig


def test_onnx_matches_pytorch_streaming(tmp_path: Path) -> None:
    import onnxruntime as ort

    torch.manual_seed(0)
    cfg = ModelConfig(encoder_channels=(16, 32, 32), gru_hidden=64, gru_layers=1)
    model = CausalHybridNet(cfg).eval()

    onnx_path = export_stateful_onnx(model, tmp_path / "streaming.onnx")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    frames = torch.randn(1, 2, 257, 10)
    pt_state = model.init_state(1, frames.device)
    ort_state = pt_state.numpy()

    for t in range(frames.shape[-1]):
        f_t = frames[:, :, :, t : t + 1]
        with torch.no_grad():
            pt_out, pt_state = model.forward_step(f_t, pt_state)
        ort_out, ort_state = sess.run(
            ["enhanced_ri", "state_out"],
            {"frame_ri": f_t.numpy(), "state_in": ort_state},
        )
        np.testing.assert_allclose(ort_out, pt_out.numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(ort_state, pt_state.numpy(), atol=1e-4, rtol=1e-4)


def test_cpu_benchmark_runs(tmp_path: Path) -> None:
    cfg = ModelConfig(encoder_channels=(16, 32, 32), gru_hidden=64, gru_layers=1)
    model = CausalHybridNet(cfg).eval()
    onnx_path = export_stateful_onnx(model, tmp_path / "bench.onnx")
    res = benchmark_onnx(
        onnx_path,
        gru_layers=cfg.gru_layers,
        gru_hidden=cfg.gru_hidden,
        n_blocks=20,
        warmup=5,
    )
    assert res["mean_ms"] > 0.0
    assert res["p99_ms"] >= res["mean_ms"]
    assert res["rtf"] > 0.0
