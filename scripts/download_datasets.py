"""CLI for listing and downloading confirmed datasets with resume & checksum support."""

from __future__ import annotations

import argparse
from pathlib import Path

from noise_drdo.data.download import DATASET_REGISTRY, TWO_GB_BYTES, download_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Download confirmed datasets for NOISE DRDO.")
    parser.add_argument("--list", action="store_true", help="List available dataset specs.")
    parser.add_argument("--dataset", type=str, help="Dataset key from registry to download.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"), help="Output directory.")
    parser.add_argument(
        "--confirm-large",
        action="store_true",
        help="Required to download datasets larger than 2 GB.",
    )
    args = parser.parse_args()

    if args.list or not args.dataset:
        print("Available datasets (nothing is downloaded automatically):")
        for key, spec in DATASET_REGISTRY.items():
            gb = spec.approx_bytes / (1024**3)
            nc = " [NON-COMMERCIAL]" if spec.non_commercial else ""
            large = " [>2GB]" if spec.approx_bytes > TWO_GB_BYTES else ""
            print(f"  - {key}: ~{gb:.2f} GB | {spec.licence}{nc}{large} | {spec.notes}")
        return

    if args.dataset not in DATASET_REGISTRY:
        raise SystemExit(f"Unknown dataset '{args.dataset}'. Run with --list to see options.")

    spec = DATASET_REGISTRY[args.dataset]
    filename = spec.url.rsplit("/", 1)[-1]
    dest = args.out_dir / spec.name / filename
    print(f"Downloading {spec.name} -> {dest}")
    download_file(
        url=spec.url,
        dest=dest,
        expected_sha256=spec.sha256,
        approx_bytes=spec.approx_bytes,
        confirm_large=args.confirm_large,
    )
    print("Done.")


if __name__ == "__main__":
    main()

