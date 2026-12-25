"""Evaluation harness for comparing enhancement methods across noise classes and SNR bins."""

from __future__ import annotations

import csv
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import soundfile as sf

from noise_drdo.metrics.efficiency import measure_rtf_and_latency
from noise_drdo.metrics.perceptual import compute_pesq_wb, compute_stoi
from noise_drdo.metrics.snr import si_snr_improvement_db, snr_improvement_db


@dataclass(frozen=True)
class EvalSample:
    """Single evaluation utterance with clean reference and optional reference mic."""

    noisy_path: Path
    clean_path: Path
    reference_path: Optional[Path]
    noise_class: str
    snr_db: float
    split: str


def _git_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def evaluate_methods(
    samples: Sequence[EvalSample],
    methods: dict[str, Callable[[np.ndarray, Optional[np.ndarray]], np.ndarray]],
    sample_rate: int = 16000,
    out_csv: Optional[Path] = None,
    out_md: Optional[Path] = None,
    compute_pesq: bool = True,
) -> list[dict[str, object]]:
    """Run all methods on samples, compute metrics, and optionally save CSV + Markdown."""
    if not samples:
        raise ValueError("samples must not be empty.")

    git_sha = _git_hash()
    per_utt_rows: list[dict[str, object]] = []

    for m_name, fn in methods.items():
        for s in samples:
            noisy, _ = sf.read(s.noisy_path, dtype="float32")
            clean, _ = sf.read(s.clean_path, dtype="float32")
            ref = None
            if s.reference_path is not None and s.reference_path.exists():
                ref, _ = sf.read(s.reference_path, dtype="float32")

            timing = measure_rtf_and_latency(lambda x: fn(x, ref), noisy, sample_rate=sample_rate)
            est = fn(noisy, ref)

            snr_imp = snr_improvement_db(est, noisy, clean)
            sisnr_imp = si_snr_improvement_db(est, noisy, clean)
            stoi_val = compute_stoi(clean, est, sample_rate=sample_rate)
            pesq_val = float("nan")
            if compute_pesq:
                try:
                    pesq_val = compute_pesq_wb(clean, est, sample_rate=sample_rate)
                except Exception as exc:
                    raise RuntimeError(
                        f"PESQ-WB computation failed for method={m_name}. "
                        "Install 'pesq' or pass --no-pesq to skip."
                    ) from exc

            per_utt_rows.append(
                {
                    "git_hash": git_sha,
                    "method": m_name,
                    "noise_class": s.noise_class,
                    "input_snr_db": s.snr_db,
                    "split": s.split,
                    "snr_imp_db": round(snr_imp, 3),
                    "sisnr_imp_db": round(sisnr_imp, 3),
                    "stoi": round(stoi_val, 4),
                    "pesq_wb": round(pesq_val, 3) if np.isfinite(pesq_val) else "nan",
                    "rtf": round(timing["rtf"], 4),
                    "elapsed_ms": round(timing["elapsed_ms"], 2),
                }
            )

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(per_utt_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_utt_rows)

    if out_md is not None:
        _write_markdown_summary(per_utt_rows, samples, out_md)

    return per_utt_rows


def _write_markdown_summary(
    rows: Sequence[dict[str, object]],
    samples: Sequence[EvalSample],
    out_md: Path,
) -> None:
    snrs = [s.snr_db for s in samples]
    snr_range = f"[{min(snrs):.1f}, {max(snrs):.1f}] dB"
    methods = list(dict.fromkeys(str(r["method"]) for r in rows))

    lines = [
        f"# Baseline Evaluation Summary (Input SNR Range: {snr_range}, N={len(samples)})\n",
        "| Method | Input SNR Range | SNR Imp. (dB) | SI-SNR Imp. (dB) | STOI | PESQ-WB | RTF |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        m_rows = [r for r in rows if r["method"] == m]
        snr_vals = [float(r["snr_imp_db"]) for r in m_rows]
        sisnr_vals = [float(r["sisnr_imp_db"]) for r in m_rows]
        stoi_vals = [float(r["stoi"]) for r in m_rows]
        pesq_vals = [float(r["pesq_wb"]) for r in m_rows if r["pesq_wb"] != "nan"]
        rtf_vals = [float(r["rtf"]) for r in m_rows]
        pesq_str = (
            f"{np.mean(pesq_vals):.2f} ± {np.std(pesq_vals):.2f}" if pesq_vals else "n/a"
        )
        lines.append(
            f"| {m} | {snr_range} | "
            f"{np.mean(snr_vals):.2f} ± {np.std(snr_vals):.2f} | "
            f"{np.mean(sisnr_vals):.2f} ± {np.std(sisnr_vals):.2f} | "
            f"{np.mean(stoi_vals):.3f} ± {np.std(stoi_vals):.3f} | "
            f"{pesq_str} | "
            f"{np.mean(rtf_vals):.3f} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

