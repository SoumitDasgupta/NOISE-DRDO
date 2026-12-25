"""Streaming 160-sample block processor, safety limiter, and file-mode runner."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import get_window

from noise_drdo.dsp.impulse.handler import ImpulseHandler
from noise_drdo.dsp.nlms.vad_nlms import VadGatedNLMS


class SafetyOutputLimiter:
    """Hard output limiter and start-up volume ramp to protect hearing."""

    def __init__(
        self,
        max_abs: float = 0.95,
        ramp_samples: int = 800,
    ) -> None:
        self.max_abs = max_abs
        self.ramp_samples = max(1, ramp_samples)
        self.sample_count = 0

    def reset(self) -> None:
        self.sample_count = 0

    def process(self, block: np.ndarray) -> np.ndarray:
        out = block.astype(np.float32, copy=True)
        if self.sample_count < self.ramp_samples:
            n = len(out)
            idx = np.arange(self.sample_count, self.sample_count + n, dtype=np.float32)
            ramp = np.minimum(1.0, idx / float(self.ramp_samples))
            out *= ramp
        self.sample_count += len(out)
        return np.clip(out, -self.max_abs, self.max_abs)


class StreamingPipeline:
    """160-sample (10 ms) streaming ANC pipeline with pre-allocated buffers."""

    def __init__(
        self,
        onnx_path: Optional[Path] = None,
        use_impulse: bool = True,
        use_nlms: bool = False,
        sample_rate: int = 16000,
        win_length: int = 320,
        hop_length: int = 160,
        n_fft: int = 512,
        gru_layers: Optional[int] = None,
        gru_hidden: Optional[int] = None,
        model_config: Optional[Path] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_fft = n_fft

        if model_config is not None and model_config.exists():
            m_cfg = yaml.safe_load(model_config.read_text(encoding="utf-8"))["model"]
            gru_layers = gru_layers or int(m_cfg["gru_layers"])
            gru_hidden = gru_hidden or int(m_cfg["gru_hidden"])
        gru_layers = gru_layers or 1
        gru_hidden = gru_hidden or 64

        self.in_buf = np.zeros(win_length, dtype=np.float32)
        self.ola_buf = np.zeros(win_length, dtype=np.float32)
        # Periodic Hann window matching torch.hann_window(win_length)
        self.window = get_window("hann", win_length, fftbins=True).astype(np.float32)

        self.sess = None
        self.state = np.zeros((gru_layers, 1, gru_hidden), dtype=np.float32)
        if onnx_path is not None:
            import onnxruntime as ort

            self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

        self.impulse = ImpulseHandler(frame_size=hop_length) if use_impulse else None
        self.nlms = VadGatedNLMS() if use_nlms else None
        self.limiter = SafetyOutputLimiter()

    def process_block(
        self,
        primary_block: np.ndarray,
        reference_block: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Process one 160-sample block and return 160 enhanced samples."""
        x = primary_block.astype(np.float32, copy=False)
        if self.sess is not None:
            self.in_buf[: self.win_length - self.hop_length] = self.in_buf[self.hop_length :]
            self.in_buf[self.win_length - self.hop_length :] = x

            spec = np.fft.rfft(self.in_buf * self.window, n=self.n_fft)
            frame_ri = np.stack([spec.real, spec.imag], axis=0)[None, :, :, None].astype(np.float32)
            est_ri, self.state = self.sess.run(
                ["enhanced_ri", "state_out"],
                {"frame_ri": frame_ri, "state_in": self.state},
            )
            est_spec = est_ri[0, 0, :, 0] + 1j * est_ri[0, 1, :, 0]
            est_frame = np.fft.irfft(est_spec, n=self.n_fft)[: self.win_length] * self.window
            self.ola_buf += est_frame.astype(np.float32)
            y = self.ola_buf[: self.hop_length].copy()
            self.ola_buf[: self.win_length - self.hop_length] = self.ola_buf[self.hop_length :]
            self.ola_buf[self.win_length - self.hop_length :] = 0.0
        else:
            y = x.copy()

        if self.impulse is not None:
            y, _ = self.impulse.process_frame(y)
        if self.nlms is not None and reference_block is not None:
            y = self.nlms.process_block(y, reference_block)

        return self.limiter.process(y)


def process_file(
    in_wav: Path,
    out_wav: Path,
    pipeline: StreamingPipeline,
) -> Path:
    """Run StreamingPipeline on a WAV file using the exact live block code path."""
    audio, sr = sf.read(in_wav, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        primary = audio[:, 0]
        ref = audio[:, 1] if audio.shape[1] > 1 else None
    else:
        primary = audio
        ref = None

    hop = pipeline.hop_length
    out = np.zeros(len(primary), dtype=np.float32)
    for start in range(0, len(primary), hop):
        end = min(start + hop, len(primary))
        p_blk = primary[start:end]
        if len(p_blk) < hop:
            p_blk = np.pad(p_blk, (0, hop - len(p_blk)))
        r_blk = None
        if ref is not None:
            r_blk = ref[start:end]
            if len(r_blk) < hop:
                r_blk = np.pad(r_blk, (0, hop - len(r_blk)))
        y_blk = pipeline.process_block(p_blk, r_blk)
        out[start:end] = y_blk[: end - start]

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, out, sr)
    return out_wav

