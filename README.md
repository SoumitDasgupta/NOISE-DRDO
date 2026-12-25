# NOISE DRDO — Hybrid AI/ML Adaptive Noise Cancellation

Causal, real-time speech enhancement for defence and mission-critical communication (16 kHz mono primary mic + optional reference mic).

> **Status:** Phase 0 (repository scaffold). No experiments have been run yet; all results tables in `docs/RESULTS.md` are empty.

## System Overview
`primary mic (+ optional reference mic) -> 16 kHz frames -> STFT (320/160/512) -> causal neural enhancement -> impulse handler -> optional VAD-gated NLMS -> iSTFT/OLA -> output`

## Targets (from Project Report)
- **SNR improvement:** > 15 dB
- **STOI:** > 0.85
- **PESQ (wideband):** > 2.5
- **End-to-end latency:** ≤ ~20 ms, **RTF:** ≪ 1
- **Deployment:** NVIDIA Jetson AGX Orin (ONNX → TensorRT), with CPU ONNX Runtime fallback.
*(All reported metrics must state the input SNR range.)*

## Quick Start
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Documentation
- [docs/DESIGN.md](docs/DESIGN.md) — Plain-English architecture and DSP/ML guide for beginners.
- [docs/REFERENCES.md](docs/REFERENCES.md) — Analysis of reference repositories (ideas & pitfalls).
- [docs/RESULTS.md](docs/RESULTS.md) — Experiment results (empty until real runs).
- [data/SOURCES.md](data/SOURCES.md) — Dataset catalog, licences, sizes, and restrictions.

