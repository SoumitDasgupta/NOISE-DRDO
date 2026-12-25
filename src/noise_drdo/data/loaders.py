"""Load SpeechItem and NoiseItem lists per split from manifest CSVs."""

from __future__ import annotations

from pathlib import Path

from noise_drdo.data.dataset import NoiseItem, SpeechItem
from noise_drdo.data.manifest import read_manifest


def load_speech_items(manifest_path: Path, split: str) -> list[SpeechItem]:
    """Load SpeechItem list for a given split from speech.csv."""
    rows = read_manifest(manifest_path)
    return [
        SpeechItem(speaker_id=r.speaker_id, path=Path(r.file_path))
        for r in rows
        if r.split == split
    ]


def load_noise_items(manifest_path: Path, split: str) -> list[NoiseItem]:
    """Load NoiseItem list for a given split from noise.csv."""
    rows = read_manifest(manifest_path)
    return [
        NoiseItem(clip_id=r.noise_clip_id, noise_class=r.noise_class, path=Path(r.file_path))
        for r in rows
        if r.split == split
    ]

