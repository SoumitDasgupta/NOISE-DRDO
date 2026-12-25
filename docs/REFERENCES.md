# Reference Repositories Analysis

> **Policy:** The three attached reference repositories were inspected **for design ideas and pitfalls only**. Zero code was copied or paraphrased; every module in `noise-drdo` is implemented independently from scratch.

---

## 1. `DRDO-ANC-main`
- **What it does:** A multi-team Python repository (`ai_engine/`, `signal_processing/`, `tests/`) proposing a hybrid classical (LMS, NLMS, spectral subtraction, Wiener) + deep-learning (CRN, DCCRN) speech-enhancement pipeline with a dataset manifest/mixer (`mixer.py`, `reference_sim.py`) and experiment configs.
- **What it lacks / pitfalls to avoid:**
  - Includes a Java Spring Boot backend (`java-backend/`) that adds complexity unrelated to embedded/edge audio deployment.
  - Some baseline/model paths need strict causal verification, explicit stateful streaming for ONNX, and an impulse-transient handler for gunshot events.
  - Must ensure speaker + noise-clip disjoint splits (never mixture-level splits) and verify metrics against standard reference packages (`pystoi`, `pesq`).
- **Ideas reused (with credit, re-implemented independently):**
  - Clean separation between classical DSP baselines (`signal_processing/`), data mixing/reference-channel simulation (`reference_sim.py`), and neural models.
  - Explicit "no claim without measured experiments" discipline noted in its README.

---

## 2. `Active-noise-cancellation-for-defence-system-main`
- **What it does:** A MATLAB-first (`defence_anc_all_in_one.m`) plus Python/Jetson (`anc_jetson.py`) real-time noise canceller operating at 16 kHz (512-sample / 32 ms frame, 128-sample / 8 ms hop) using an SPP-MMSE noise tracker, a GRU mask network exported to ONNX/TensorRT, a `-30 dB` mask floor, and overlap-add, with `--list-devices`, `--file`, `--live`, and `--bench` modes.
- **What it lacks / pitfalls to avoid:**
  - Magnitude-only masking (uses noisy phase rather than complex spectral enhancement).
  - No training/dataset/split/evaluation harness in the repo—only pre-exported weights/audio (`enhanced.wav`), which makes it hard to verify train/test separation or reproduce reported quality.
  - 32 ms frame size exceeds our 20 ms window / ~20 ms latency target.
- **Ideas reused (with credit, re-implemented independently):**
  - **Noise-tracker estimate** as an auxiliary input feature to the network.
  - **Mask floor around `-30 dB`** to avoid musical noise and unnatural total-silence dropouts.
  - **Stateful GRU** with explicit hidden-state inputs/outputs so ONNX Runtime / TensorRT can stream frame-by-frame.
  - **CLI modes** (`--list-devices`, `--file`, `--live`, `--bench`) for hardware-free testing and live benchmarking.

---

## 3. `Hybrid_AI-ML_noise_cancellation_for_defence-main`
- **What it does:** A compact Temporal Convolutional Network (TCN) notebook (`TCN_mode_anc.ipynb`) trained on mixed clean/noisy speech (~50,000 mixtures from 23,480 clips across stationary, non-stationary, and impulsive classes), exported to FP32 and INT8 ONNX (`denoiser_fp32.onnx`, `denoiser_int8.onnx`) for Raspberry Pi 5 deployment.
- **What it lacks / pitfalls to avoid:**
  - Notebook-only training workflow without modular unit tests, automated causality checks, or documented speaker/clip-disjoint split verification.
  - Risk of non-causal convolutions if padding is symmetric rather than causal, and no reference-mic NLMS or dedicated impulse handler.
  - No published reproducible evaluation table with input SNR ranges, STOI, and PESQ-WB side-by-side.
- **Ideas reused (with credit, re-implemented independently):**
  - **Three-tier defence noise taxonomy** (stationary, non-stationary, impulsive) for structured per-class evaluation.
  - **FP32 → INT8 ONNX quantisation workflow** for CPU/edge deployment benchmarking.

---

## Key Mistakes We Explicitly Avoid
1. No validation/test split, or metrics computed against mismatched clean/noisy files.
2. Non-causal models described as real-time (we enforce zero look-ahead and an automated causality test).
3. Blind (no-reference) SNR presented as perceptual quality (we always compute SI-SNR, SNR, STOI, and PESQ-WB against clean references).
4. Magnitude-only masking with noisy phase (we enhance both real and imaginary components via complex masking).
5. Training and testing on noise from the same clip/generator (we split by both speaker AND noise clip, plus hold out unseen noise classes).
6. Hard-coded or unsupported performance claims (every table stays empty until produced by a real run).

