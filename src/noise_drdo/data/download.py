"""Dataset downloader with resume support, SHA-256 verification, and >2 GB guard."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

TWO_GB_BYTES = 2 * 1024 * 1024 * 1024


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata for a downloadable dataset."""

    name: str
    url: str
    approx_bytes: int
    sha256: Optional[str]
    licence: str
    non_commercial: bool
    notes: str = ""


DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "cmu_arctic_slt": DatasetSpec(
        name="cmu_arctic_slt",
        url="http://festvox.org/cmu_arctic/packed/cmu_us_slt_arctic-0.95-release.tar.bz2",
        approx_bytes=120 * 1024 * 1024,
        sha256=None,
        licence="Permissive (CMU ARCTIC)",
        non_commercial=False,
        notes="Small single-speaker clean speech set for smoke tests.",
    ),
    "esc50": DatasetSpec(
        name="esc50",
        url="https://github.com/karoldvl/ESC-50/archive/master.zip",
        approx_bytes=650 * 1024 * 1024,
        sha256=None,
        licence="CC BY-NC 3.0",
        non_commercial=True,
        notes="Includes helicopter, siren, engine, airplane, wind, fireworks.",
    ),
    "librispeech_dev_clean": DatasetSpec(
        name="librispeech_dev_clean",
        url="https://www.openslr.org/resources/12/dev-clean.tar.gz",
        approx_bytes=350 * 1024 * 1024,
        sha256=None,
        licence="CC BY 4.0",
        non_commercial=False,
        notes="Clean speech validation/test subset.",
    ),
    "librispeech_train_clean_100": DatasetSpec(
        name="librispeech_train_clean_100",
        url="https://www.openslr.org/resources/12/train-clean-100.tar.gz",
        approx_bytes=6_300 * 1024 * 1024,
        sha256=None,
        licence="CC BY 4.0",
        non_commercial=False,
        notes=">2 GB: requires explicit --confirm-large.",
    ),
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file(
    url: str,
    dest: Path,
    expected_sha256: Optional[str] = None,
    approx_bytes: int = 0,
    confirm_large: bool = False,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Download a file with HTTP Range resume and optional SHA-256 verification.

    Raises PermissionError if approx_bytes > 2 GB and confirm_large is False.
    """
    if approx_bytes > TWO_GB_BYTES and not confirm_large:
        raise PermissionError(
            f"Refusing to download {dest.name} (~{approx_bytes / (1024**3):.2f} GB > 2 GB) "
            "without confirm_large=True."
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0

    req = urllib.request.Request(url)
    if existing > 0:
        req.add_header("Range", f"bytes={existing}-")

    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        with dest.open(mode) as fh:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)

    if expected_sha256 is not None:
        actual = sha256_file(dest)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {dest}: expected {expected_sha256}, got {actual}"
            )
    return dest

