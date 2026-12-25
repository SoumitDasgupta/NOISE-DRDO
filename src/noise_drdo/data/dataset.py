"""On-the-fly PyTorch Dataset for mixing clean speech and noise without storing full mixtures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from noise_drdo.data.mixer import loop_or_crop, mix_utterance
from noise_drdo.data.taxonomy import is_impulsive


@dataclass(frozen=True)
class SpeechItem:
    """Clean speech item (file path or in-memory array)."""

    speaker_id: str
    path: Optional[Path] = None
    audio: Optional[np.ndarray] = None


@dataclass(frozen=True)
class NoiseItem:
    """Noise item (file path or in-memory array)."""

    clip_id: str
    noise_class: str
    path: Optional[Path] = None
    audio: Optional[np.ndarray] = None


def _load_mono(item_path: Optional[Path], item_audio: Optional[np.ndarray]) -> np.ndarray:
    if item_audio is not None:
        arr = np.asarray(item_audio, dtype=np.float32)
    elif item_path is not None:
        arr, _ = sf.read(item_path, dtype="float32", always_2d=False)
    else:
        raise ValueError("Item must provide either path or audio.")
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1)
    return arr.astype(np.float32, copy=False)


class OnTheFlyMixDataset(Dataset):
    """Generates noisy/clean/reference segments on the fly during training."""

    def __init__(
        self,
        speech_items: Sequence[SpeechItem],
        noise_items: Sequence[NoiseItem],
        sample_rate: int = 16000,
        segment_sec: float = 4.0,
        snr_db_range: tuple[float, float] = (-5.0, 20.0),
        two_noise_prob: float = 0.3,
        reverb_prob: float = 0.3,
        clipping_prob: float = 0.1,
        sim_reference: bool = True,
        gain_db_range: tuple[float, float] = (-6.0, 6.0),
        rms_normalize: bool = True,
        seed: int = 42,
        length: Optional[int] = None,
        transform: Optional[Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]] = None,
    ) -> None:
        if not speech_items or not noise_items:
            raise ValueError("speech_items and noise_items must both be non-empty.")
        self.speech_items = list(speech_items)
        self.noise_items = list(noise_items)
        self.sample_rate = sample_rate
        self.segment_samples = int(round(segment_sec * sample_rate))
        self.snr_db_range = snr_db_range
        self.two_noise_prob = two_noise_prob
        self.reverb_prob = reverb_prob
        self.clipping_prob = clipping_prob
        self.sim_reference = sim_reference
        self.gain_db_range = gain_db_range
        self.rms_normalize = rms_normalize
        self.seed = seed
        self.epoch = 0
        self._length = length if length is not None else len(self.speech_items)
        self.transform = transform

    def set_epoch(self, epoch: int) -> None:
        """Update epoch counter so training mixtures change every epoch."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str | float]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx)
        sp_idx = int(rng.integers(0, len(self.speech_items))) if self.epoch > 0 else (idx % len(self.speech_items))
        sp_item = self.speech_items[sp_idx]
        n_idx = int(rng.integers(0, len(self.noise_items)))
        n_item = self.noise_items[n_idx]

        clean_raw = _load_mono(sp_item.path, sp_item.audio)
        clean_seg = loop_or_crop(clean_raw, self.segment_samples, rng)

        noise_raw = _load_mono(n_item.path, n_item.audio)
        noise_sec = None
        if len(self.noise_items) > 1 and rng.random() < self.two_noise_prob:
            n2_item = self.noise_items[int(rng.integers(0, len(self.noise_items)))]
            noise_sec = _load_mono(n2_item.path, n2_item.audio)

        snr_db = float(rng.uniform(*self.snr_db_range))
        mixed = mix_utterance(
            clean=clean_seg,
            noise_primary=noise_raw,
            snr_db=snr_db,
            rng=rng,
            noise_secondary=noise_sec,
            is_impulsive_noise=is_impulsive(n_item.noise_class),
            reverb_prob=self.reverb_prob,
            clipping_prob=self.clipping_prob,
            sample_rate=self.sample_rate,
            sim_reference=self.sim_reference,
            gain_db_range=self.gain_db_range,
            rms_normalize=self.rms_normalize,
        )

        sample: dict[str, torch.Tensor | str | float] = {
            "noisy": torch.from_numpy(mixed["noisy"]),
            "clean": torch.from_numpy(mixed["clean"]),
            "snr_db": snr_db,
            "noise_class": n_item.noise_class,
            "speaker_id": sp_item.speaker_id,
        }
        if "reference" in mixed:
            sample["reference"] = torch.from_numpy(mixed["reference"])
        return sample

