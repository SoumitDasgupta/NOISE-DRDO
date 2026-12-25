"""Manifest CSV I/O, speaker+clip-disjoint splitting, and leakage verification."""

from __future__ import annotations

import csv
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

from noise_drdo.data.taxonomy import get_noise_category

MANIFEST_COLUMNS = [
    "file_path",
    "noise_class",
    "noise_category",
    "noise_clip_id",
    "snr_db",
    "speaker_id",
    "room",
    "split",
]


@dataclass(frozen=True)
class ManifestRow:
    """Single row in a dataset manifest CSV."""

    file_path: str
    noise_class: str
    noise_category: str
    noise_clip_id: str
    snr_db: float
    speaker_id: str
    room: str
    split: str


def _split_ids(
    ids: Sequence[str],
    ratios: tuple[float, float, float],
    rng: random.Random,
) -> dict[str, str]:
    """Deterministically assign unique IDs to train/val/test."""
    unique = sorted(set(ids))
    rng.shuffle(unique)
    n = len(unique)
    n_train = max(1, int(round(n * ratios[0]))) if n >= 3 else max(1, n - 2)
    n_val = max(1, int(round(n * ratios[1]))) if n >= 3 else (1 if n >= 2 else 0)
    if n_train + n_val >= n and n >= 3:
        n_train = n - 2
        n_val = 1

    mapping: dict[str, str] = {}
    for i, item in enumerate(unique):
        if i < n_train:
            mapping[item] = "train"
        elif i < n_train + n_val:
            mapping[item] = "val"
        else:
            mapping[item] = "test"
    return mapping


def build_disjoint_splits(
    speakers: Sequence[str],
    noise_clips: Sequence[tuple[str, str]],
    unseen_noise_classes: Iterable[str] = ("siren", "artillery"),
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> tuple[dict[str, str], dict[str, str]]:
    """Split speakers and noise clips into disjoint train/val/test/unseen_test sets.

    Args:
        speakers: Sequence of speaker IDs.
        noise_clips: Sequence of (noise_clip_id, noise_class) pairs.
        unseen_noise_classes: Noise classes held out entirely into 'unseen_test'.
        ratios: (train, val, test) proportions.
        seed: Random seed for reproducibility.

    Returns:
        (speaker_to_split, clip_to_split)
    """
    rng = random.Random(seed)
    unseen_set = {c.strip().lower() for c in unseen_noise_classes}

    seen_clip_ids: list[str] = []
    clip_to_split: dict[str, str] = {}
    for clip_id, n_cls in noise_clips:
        get_noise_category(n_cls)  # validate class
        if n_cls.strip().lower() in unseen_set:
            clip_to_split[clip_id] = "unseen_test"
        else:
            seen_clip_ids.append(clip_id)

    speaker_to_split = _split_ids(speakers, ratios, rng)
    seen_clip_splits = _split_ids(seen_clip_ids, ratios, rng)
    clip_to_split.update(seen_clip_splits)
    return speaker_to_split, clip_to_split


def check_no_leakage(rows: Sequence[ManifestRow]) -> None:
    """Raise ValueError if any speaker_id or noise_clip_id appears in multiple splits."""
    speaker_splits: dict[str, set[str]] = {}
    clip_splits: dict[str, set[str]] = {}

    for row in rows:
        speaker_splits.setdefault(row.speaker_id, set()).add(row.split)
        clip_splits.setdefault(row.noise_clip_id, set()).add(row.split)

    leaked_speakers = {s: sp for s, sp in speaker_splits.items() if len(sp) > 1}
    leaked_clips = {c: sp for c, sp in clip_splits.items() if len(sp) > 1}

    if leaked_speakers or leaked_clips:
        raise ValueError(
            f"Data leakage detected! Leaked speakers: {leaked_speakers}; "
            f"Leaked noise clips: {leaked_clips}"
        )


def write_manifest(rows: Sequence[ManifestRow], path: Path) -> Path:
    """Write manifest rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
    return path


def read_manifest(path: Path) -> list[ManifestRow]:
    """Read manifest rows from CSV."""
    rows: list[ManifestRow] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for item in reader:
            rows.append(
                ManifestRow(
                    file_path=item["file_path"],
                    noise_class=item["noise_class"],
                    noise_category=item["noise_category"],
                    noise_clip_id=item["noise_clip_id"],
                    snr_db=float(item["snr_db"]),
                    speaker_id=item["speaker_id"],
                    room=item["room"],
                    split=item["split"],
                )
            )
    return rows

