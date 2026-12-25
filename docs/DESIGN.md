# NOISE DRDO — System Design (Plain-English Guide)

This document explains *why* and *how* each part of the system works so all 5 team members can read, debug, and explain it clearly.

## 1. Signal Flow
```text
Primary Mic (speech + noise) ──┐
                               ├──► 16 kHz Framing ──► STFT (20 ms win, 10 ms hop, 512 FFT)
Reference Mic (mostly noise) ──┘                               │
                                                               ▼
                                                    Causal Neural Network
                                                    (Full-band + Sub-band)
                                                               │
                                                               ▼
                                                    iSTFT / Overlap-Add
                                                               │
                                                               ▼
                                                    Impulse Handler (transient gate)
                                                               │
                                                               ▼
                                                    Optional VAD-Gated NLMS (uses ref mic)
                                                               │
                                                               ▼
                                                    Safety Limiter ──► Headset Output
```
*(Note: The exact ordering of iSTFT vs. impulse handler / NLMS is configurable in `configs/default.yaml`; by default, time-domain NLMS and impulse gating run after iSTFT/OLA.)*

## 2. Why Causal & Streaming?
In live radio/headset communication, we cannot wait for future audio. A **causal** model only uses past and current samples (`center=False` in STFT, causal 1D/2D convolutions that pad only on the left, and unidirectional GRUs). With a 20 ms window (320 samples) and 10 ms hop (160 samples) at 16 kHz, the algorithmic latency is 20 ms (10 ms hop + 10 ms overlap).

## 3. Why Complex Masking + Sub-Bands?
- **Complex STFT (Real + Imaginary):** Keeping both real and imaginary parts lets the model fix *phase* distortions as well as magnitude, avoiding the hollow/robotic sound of magnitude-only masks.
- **Full-band + Sub-band paths:** A full-band encoder sees global patterns (e.g. harmonic helicopter rotor blades), while sub-band branches (0–1 kHz, 1–4 kHz, 4–8 kHz) focus on local speech formants and keep parameter count under 2M.
- **Mask floor (−30 dB):** Clamping the minimum gain prevents complete silence ("dead air") and reduces musical-noise artefacts.

## 4. Impulse Handler & Optional NLMS
- **Impulse Handler:** Gunshots and explosions are short and extremely loud; they can saturate a GRU's hidden state for several frames. A lightweight energy-ratio/transient detector flags sudden spikes and applies fast gain reduction (or dedicated suppression) so the main model recovers immediately.
- **NLMS (Normalized Least Mean Squares):** If a second reference mic is available, NLMS estimates the linear acoustic path from the noise source to the primary mic and subtracts residual correlated noise. A **VAD gate** freezes filter adaptation whenever the user is speaking so it never cancels the user's voice.

## 5. Module Map
- `src/noise_drdo/data/` — Downloaders, noise taxonomy, mixer, manifest builder, speaker+clip-disjoint splits, leakage check, on-the-fly PyTorch `Dataset`.
- `src/noise_drdo/features/` — Causal STFT/iSTFT and online noise tracker.
- `src/noise_drdo/models/` — Tiny and Base causal hybrid DCCRN-style models with streaming `step()` support.
- `src/noise_drdo/losses/` — SI-SNR, power-compressed complex L1, multi-resolution STFT, and perceptual frequency-weighted loss.
- `src/noise_drdo/dsp/` — Classical causal baselines (Butterworth, spectral subtraction, Wiener, LMS/NLMS), impulse handler, and VAD-gated NLMS.
- `src/noise_drdo/metrics/` — SI-SNR/SNR improvement, STOI (`pystoi`), PESQ-WB (`pesq`), latency, RTF, params, MACs.
- `src/noise_drdo/eval/` — Evaluation harness generating CSVs, Markdown tables, and plots.
- `src/noise_drdo/export/` — Stateful ONNX export, FP16/INT8 quantisation, CPU/TensorRT benchmarking.
- `src/noise_drdo/realtime/` — `sounddevice` live loop, file mode, safety limiter, and Gradio demo.

