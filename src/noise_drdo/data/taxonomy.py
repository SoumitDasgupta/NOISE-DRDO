"""Noise taxonomy for defence and mission-critical audio."""

from __future__ import annotations

NOISE_TAXONOMY: dict[str, tuple[str, ...]] = {
    "stationary": ("engine", "wind", "vehicle", "drilling"),
    "non_stationary": ("helicopter", "siren", "drone", "airplane"),
    "impulsive": ("gunshot", "artillery", "explosion", "fireworks"),
}

CLASS_TO_CATEGORY: dict[str, str] = {
    cls: cat for cat, classes in NOISE_TAXONOMY.items() for cls in classes
}


def get_noise_category(noise_class: str) -> str:
    """Return the broad noise category ('stationary', 'non_stationary', 'impulsive')."""
    key = noise_class.strip().lower()
    if key not in CLASS_TO_CATEGORY:
        raise ValueError(
            f"Unknown noise class '{noise_class}'. Valid classes: {sorted(CLASS_TO_CATEGORY)}"
        )
    return CLASS_TO_CATEGORY[key]


def is_impulsive(noise_class: str) -> bool:
    """Return True if the noise class belongs to the impulsive category."""
    return get_noise_category(noise_class) == "impulsive"

