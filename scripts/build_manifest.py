"""Build speaker- and clip-disjoint speech & noise manifests from data/raw/."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from noise_drdo.data.manifest import (
    ManifestRow,
    build_disjoint_splits,
    check_no_leakage,
    write_manifest,
)
from noise_drdo.data.taxonomy import get_noise_category

URBANSOUND_MAP = {
    "gun_shot": "gunshot",
    "siren": "siren",
    "engine_idling": "engine",
    "drilling": "drilling",
}

ESC50_MAP = {
    "helicopter": "helicopter",
    "siren": "siren",
    "engine": "engine",
    "airplane": "airplane",
    "wind": "wind",
    "fireworks": "fireworks",
}

UNSEEN_CLASSES = {"siren", "fireworks"}


def _scan_librispeech(raw_dir: Path, seed: int) -> list[ManifestRow]:
    """Scan LibriSpeech train-clean-100; speaker_id = folder name."""
    root = raw_dir / "LibriSpeech" / "train-clean-100"
    if not root.exists():
        print(f"[skip] LibriSpeech not found at {root}")
        return []

    files = sorted(root.rglob("*.flac")) + sorted(root.rglob("*.wav"))
    speakers = sorted({p.parent.parent.name for p in files})
    spk_splits, _ = build_disjoint_splits(
        speakers=speakers,
        noise_clips=[],
        unseen_noise_classes=UNSEEN_CLASSES,
        seed=seed,
    )
    rows = []
    for p in files:
        spk = p.parent.parent.name
        rows.append(
            ManifestRow(
                file_path=p.as_posix(),
                noise_class="clean_speech",
                noise_category="speech",
                noise_clip_id=f"speech_{p.stem}",
                snr_db=0.0,
                speaker_id=spk,
                room="librispeech",
                split=spk_splits[spk],
            )
        )
    return rows


def _scan_urbansound8k(raw_dir: Path) -> list[ManifestRow]:
    """Scan UrbanSound8K using metadata/UrbanSound8K.csv; split by fold."""
    root = raw_dir / "UrbanSound8K"
    meta = root / "metadata" / "UrbanSound8K.csv"
    if not meta.exists():
        print(f"[skip] UrbanSound8K metadata not found at {meta}")
        return []

    rows: list[ManifestRow] = []
    with meta.open("r", encoding="utf-8") as fh:
        for item in csv.DictReader(fh):
            raw_cls = item["class"].strip()
            if raw_cls not in URBANSOUND_MAP:
                continue
            n_cls = URBANSOUND_MAP[raw_cls]
            fold = int(item["fold"])
            if n_cls in UNSEEN_CLASSES:
                split = "unseen_test"
            elif fold <= 8:
                split = "train"
            elif fold == 9:
                split = "val"
            else:
                split = "test"

            wav_path = root / "audio" / f"fold{fold}" / item["slice_file_name"]
            rows.append(
                ManifestRow(
                    file_path=wav_path.as_posix(),
                    noise_class=n_cls,
                    noise_category=get_noise_category(n_cls),
                    noise_clip_id=f"us8k_{item['slice_file_name']}",
                    snr_db=0.0,
                    speaker_id=f"us8k_fold{fold}",
                    room="urbansound8k",
                    split=split,
                )
            )
    return rows


def _scan_esc50(raw_dir: Path, seed: int) -> list[ManifestRow]:
    """Scan ESC-50 using meta/esc50.csv; hold out siren and fireworks as unseen_test."""
    root = raw_dir / "ESC-50"
    meta = root / "meta" / "esc50.csv"
    if not meta.exists():
        print(f"[skip] ESC-50 metadata not found at {meta}")
        return []

    items = []
    with meta.open("r", encoding="utf-8") as fh:
        for item in csv.DictReader(fh):
            cat = item["category"].strip()
            if cat in ESC50_MAP:
                items.append((item["filename"], ESC50_MAP[cat]))

    clips = [(f"esc50_{fn}", cls) for fn, cls in items]
    _, clip_splits = build_disjoint_splits(
        speakers=[],
        noise_clips=clips,
        unseen_noise_classes=UNSEEN_CLASSES,
        seed=seed,
    )
    rows = []
    for fn, n_cls in items:
        cid = f"esc50_{fn}"
        rows.append(
            ManifestRow(
                file_path=(root / "audio" / fn).as_posix(),
                noise_class=n_cls,
                noise_category=get_noise_category(n_cls),
                noise_clip_id=cid,
                snr_db=0.0,
                speaker_id="esc50_na",
                room="esc50",
                split=clip_splits[cid],
            )
        )
    return rows


def _scan_generic_noise(
    folder: Path,
    prefix: str,
    default_class: str,
    seed: int,
) -> list[ManifestRow]:
    """Scan DEMAND or Zenodo gunshot folders if present."""
    if not folder.exists():
        print(f"[skip] {prefix} not found at {folder}")
        return []
    files = sorted(folder.rglob("*.wav")) + sorted(folder.rglob("*.flac"))
    if not files:
        return []
    clips = [(f"{prefix}_{p.stem}", default_class) for p in files]
    _, clip_splits = build_disjoint_splits(
        speakers=[],
        noise_clips=clips,
        unseen_noise_classes=UNSEEN_CLASSES,
        seed=seed,
    )
    return [
        ManifestRow(
            file_path=p.as_posix(),
            noise_class=default_class,
            noise_category=get_noise_category(default_class),
            noise_clip_id=f"{prefix}_{p.stem}",
            snr_db=0.0,
            speaker_id=f"{prefix}_na",
            room=prefix,
            split=clip_splits[f"{prefix}_{p.stem}"],
        )
        for p in files
    ]


def build_manifests(
    raw_dir: Path = Path("data/raw"),
    out_dir: Path = Path("data/manifests"),
    seed: int = 42,
) -> tuple[list[ManifestRow], list[ManifestRow]]:
    """Scan data/raw/, write speech.csv and noise.csv, and verify zero leakage."""
    speech_rows = _scan_librispeech(raw_dir, seed)
    noise_rows = (
        _scan_urbansound8k(raw_dir)
        + _scan_esc50(raw_dir, seed)
        + _scan_generic_noise(raw_dir / "DEMAND", "demand", "vehicle", seed)
        + _scan_generic_noise(raw_dir / "zenodo_gunshot", "zenodo", "gunshot", seed)
    )

    if speech_rows:
        check_no_leakage(speech_rows)
        write_manifest(speech_rows, out_dir / "speech.csv")
    if noise_rows:
        check_no_leakage(noise_rows)
        write_manifest(noise_rows, out_dir / "noise.csv")

    print("Speech counts by split:", dict(Counter(r.split for r in speech_rows)))
    print("Noise counts by split:", dict(Counter(r.split for r in noise_rows)))
    print("Noise counts by class:", dict(Counter(r.noise_class for r in noise_rows)))
    return speech_rows, noise_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build speech & noise manifests from data/raw/.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/manifests"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_manifests(args.raw_dir, args.out_dir, args.seed)


if __name__ == "__main__":
    main()
