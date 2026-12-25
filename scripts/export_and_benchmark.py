"""Export CausalHybridNet to stateful ONNX, quantize to INT8, and benchmark on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path

from noise_drdo.export.benchmark import benchmark_onnx
from noise_drdo.export.onnx_export import export_stateful_onnx, quantize_onnx_int8
from noise_drdo.models.causal_hybrid import CausalHybridNet, ModelConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark stateful ONNX model.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/export"))
    parser.add_argument("--n-blocks", type=int, default=200)
    args = parser.parse_args()

    cfg = ModelConfig(encoder_channels=(16, 32, 32), gru_hidden=64, gru_layers=1)
    model = CausalHybridNet(cfg).eval()

    fp32_path = export_stateful_onnx(model, args.out_dir / "model_fp32.onnx")
    int8_path = quantize_onnx_int8(fp32_path, args.out_dir / "model_int8.onnx")

    res_fp32 = benchmark_onnx(
        fp32_path,
        gru_layers=cfg.gru_layers,
        gru_hidden=cfg.gru_hidden,
        n_blocks=args.n_blocks,
    )
    res_int8 = benchmark_onnx(
        int8_path,
        gru_layers=cfg.gru_layers,
        gru_hidden=cfg.gru_hidden,
        n_blocks=args.n_blocks,
    )
    print("CPU ONNX FP32:", res_fp32)
    print("CPU ONNX INT8:", res_int8)
    print(
        "\nJetson AGX Orin TensorRT commands (UNTESTED - run on real Jetson hardware):\n"
        f"  trtexec --onnx={fp32_path} --fp16 --saveEngine=model_fp16.engine\n"
        f"  trtexec --onnx={fp32_path} --int8 --saveEngine=model_int8.engine"
    )


if __name__ == "__main__":
    main()

