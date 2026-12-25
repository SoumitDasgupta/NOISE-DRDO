"""Lightweight Gradio demo for noisy vs enhanced playback, spectrograms, and metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from noise_drdo.metrics.perceptual import compute_stoi
from noise_drdo.metrics.snr import si_snr_improvement_db, snr_improvement_db
from noise_drdo.realtime.processor import StreamingPipeline


def enhance_audio(
    noisy_tuple: tuple[int, np.ndarray],
    clean_tuple: Optional[tuple[int, np.ndarray]] = None,
    onnx_path: Optional[Path] = None,
):
    """Run StreamingPipeline on uploaded/recorded audio and return enhanced audio + metrics."""
    sr, noisy = noisy_tuple
    noisy_f = noisy.astype(np.float32)
    if np.max(np.abs(noisy_f)) > 1.0:
        noisy_f = noisy_f / 32768.0
    if noisy_f.ndim > 1:
        noisy_f = np.mean(noisy_f, axis=-1)

    pipe = StreamingPipeline(onnx_path=onnx_path, sample_rate=sr)
    out = np.zeros_like(noisy_f)
    hop = pipe.hop_length
    for start in range(0, len(noisy_f), hop):
        end = min(start + hop, len(noisy_f))
        blk = noisy_f[start:end]
        if len(blk) < hop:
            blk = np.pad(blk, (0, hop - len(blk)))
        out[start:end] = pipe.process_block(blk)[: end - start]

    metrics_text = "No clean reference provided."
    if clean_tuple is not None:
        _, clean = clean_tuple
        clean_f = clean.astype(np.float32)
        if np.max(np.abs(clean_f)) > 1.0:
            clean_f = clean_f / 32768.0
        snr_imp = snr_improvement_db(out, noisy_f, clean_f)
        sisnr_imp = si_snr_improvement_db(out, noisy_f, clean_f)
        stoi_val = compute_stoi(clean_f, out, sample_rate=sr)
        metrics_text = f"SNR Imp: {snr_imp:.2f} dB | SI-SNR Imp: {sisnr_imp:.2f} dB | STOI: {stoi_val:.3f}"

    return (sr, out), metrics_text


def launch_demo(onnx_path: Optional[Path] = None) -> None:
    """Launch Gradio web UI."""
    import gradio as gr

    demo = gr.Interface(
        fn=lambda noisy, clean: enhance_audio(noisy, clean, onnx_path=onnx_path),
        inputs=[
            gr.Audio(type="numpy", label="Noisy Input"),
            gr.Audio(type="numpy", label="Optional Clean Reference"),
        ],
        outputs=[
            gr.Audio(type="numpy", label="Enhanced Output"),
            gr.Textbox(label="Objective Metrics"),
        ],
        title="NOISE DRDO — Causal Adaptive Noise Cancellation",
    )
    demo.launch()

