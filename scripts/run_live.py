"""CLI for live, dry-run, and file-based real-time ANC."""

from __future__ import annotations

import argparse
from pathlib import Path

from noise_drdo.realtime.live_runner import list_audio_devices, run_dry_run, run_live
from noise_drdo.realtime.processor import StreamingPipeline, process_file


def main() -> None:
    parser = argparse.ArgumentParser(description="NOISE DRDO real-time & file-mode runner.")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--file", type=Path, default=None, help="Input WAV for file mode.")
    parser.add_argument("--out", type=Path, default=Path("outputs/enhanced.wav"))
    parser.add_argument("--onnx", type=Path, default=None, help="Optional stateful ONNX model.")
    parser.add_argument("--in-dev", type=int, default=None)
    parser.add_argument("--out-dev", type=int, default=None)
    args = parser.parse_args()

    if args.list_devices:
        list_audio_devices()
        return

    pipeline = StreamingPipeline(onnx_path=args.onnx)

    if args.dry_run:
        stats = run_dry_run(pipeline)
        print("Dry-run stats:", stats)
    elif args.file is not None:
        out_p = process_file(args.file, args.out, pipeline)
        print(f"Processed {args.file} -> {out_p}")
    elif args.live:
        run_live(pipeline, in_dev=args.in_dev, out_dev=args.out_dev)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

