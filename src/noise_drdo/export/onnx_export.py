"""Stateful ONNX export and INT8 dynamic quantisation for CausalHybridNet."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from noise_drdo.models.causal_hybrid import CausalHybridNet


class StreamingStepWrapper(nn.Module):
    """Wraps CausalHybridNet.forward_step for explicit-state ONNX export."""

    def __init__(self, model: CausalHybridNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        frame_ri: torch.Tensor,
        state_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_step(frame_ri, state_in)


def export_stateful_onnx(
    model: CausalHybridNet,
    out_path: Path,
    n_freq_bins: int = 257,
    opset_version: int = 17,
) -> Path:
    """Export CausalHybridNet streaming step to ONNX with explicit hidden state."""
    model.eval()
    wrapper = StreamingStepWrapper(model).eval()
    dummy_frame = torch.randn(1, model.cfg.in_channels, n_freq_bins, 1)
    dummy_state = model.init_state(1, dummy_frame.device)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_frame, dummy_state),
        str(out_path),
        input_names=["frame_ri", "state_in"],
        output_names=["enhanced_ri", "state_out"],
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )
    return out_path


def quantize_onnx_int8(onnx_path: Path, out_path: Path) -> Path:
    """Apply dynamic INT8 quantisation to an exported ONNX model."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(out_path),
        weight_type=QuantType.QInt8,
    )
    return out_path

