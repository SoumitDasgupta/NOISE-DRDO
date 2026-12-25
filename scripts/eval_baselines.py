"""Evaluate classical causal baselines on a manifest CSV and output CSV + Markdown."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from noise_drdo.data.manifest import read_manifest
from noise_drdo.dsp.baselines.adaptive import lms_filter, nlms_filter
from noise_drdo.dsp.baselines.butterworth import butterworth_bandpass
from noise_drdo.dsp.baselines.spectral_subtraction import spectral_subtraction
from noise_drdo.dsp.baselines.wiener import wiener_filter
from noise_drdo.eval.harness import EvalSample, evaluate_methods


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate classical DSP baselines.")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/sample_50.csv"))
    parser.add_argument("--limit", type=int, default=10, help="Max utterances to evaluate.")
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/baselines_eval.csv"))
    parser.add_argument("--out-md", type=Path, default=Path("outputs/baselines_eval.md"))
    parser.add_argument("--no-pesq", action="store_true", help="Skip PESQ-WB computation.")
    args = parser.parse_args()

    rows = read_manifest(args.manifest)[: args.limit]
    samples: list[EvalSample] = []
    for r in rows:
        noisy_p = Path(r.file_path)
        clean_p = Path(str(noisy_p).replace("_noisy.wav", "_clean.wav"))
        ref_p = Path(str(noisy_p).replace("_noisy.wav", "_ref.wav"))
        samples.append(
            EvalSample(
                noisy_path=noisy_p,
                clean_path=clean_p,
                reference_path=ref_p if ref_p.exists() else None,
                noise_class=r.noise_class,
                snr_db=r.snr_db,
                split=r.split,
            )
        )

    methods = {
        "noisy": lambda x, ref: x,
        "bandpass_300_3400": lambda x, ref: butterworth_bandpass(x),
        "spectral_subtraction": lambda x, ref: spectral_subtraction(x),
        "wiener": lambda x, ref: wiener_filter(x),
        "lms": lambda x, ref: lms_filter(x, ref if ref is not None else np.zeros_like(x)),
        "nlms": lambda x, ref: nlms_filter(x, ref if ref is not None else np.zeros_like(x)),
    }

    evaluate_methods(
        samples,
        methods,
        out_csv=args.out_csv,
        out_md=args.out_md,
        compute_pesq=not args.no_pesq,
    )
    print(f"Saved baseline evaluation to {args.out_csv} and {args.out_md}")


if __name__ == "__main__":
    main()

