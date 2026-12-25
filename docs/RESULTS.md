# Experiment Results

> **Rule:** All tables below remain **empty** until populated by real runs of the evaluation and benchmark scripts. Never fabricate, estimate, or hard-code numbers. Every reported metric must state the **input SNR range** and dataset split.

## 1. Main Comparison (Test Set — Input SNR Range: `TBD`)

| Method | Input SNR Range | SNR Imp. (dB) | SI-SNR Imp. (dB) | STOI | PESQ-WB | Latency (ms) | RTF |
|---|---|---:|---:|---:|---:|---:|---:|
| Noisy input | – | – | – | – | – | – | – |
| Butterworth 300–3400 Hz | – | – | – | – | – | – | – |
| Spectral subtraction | – | – | – | – | – | – | – |
| Wiener filter | – | – | – | – | – | – | – |
| LMS only | – | – | – | – | – | – | – |
| NLMS only | – | – | – | – | – | – | – |
| Proposed model (alone) | – | – | – | – | – | – | – |
| + Impulse handler | – | – | – | – | – | – | – |
| + Impulse handler + NLMS | – | – | – | – | – | – | – |

## 2. Per-Noise-Class & Unseen-Noise Results (`TBD`)
*Populated in Phases 2–4.*

## 3. Ablations (`TBD`)
*Sub-band vs. full-band only; with vs. without perceptual loss; FP32 vs. FP16 vs. INT8.*

## 4. Edge Benchmark (`TBD`)
*CPU (ONNX Runtime) and Jetson AGX Orin (TensorRT — UNTESTED until run on real hardware).*

