"""Phase 0 smoke tests: package imports and YAML configuration loading."""

from pathlib import Path
import yaml

import noise_drdo
import noise_drdo.data
import noise_drdo.features
import noise_drdo.models
import noise_drdo.losses
import noise_drdo.dsp
import noise_drdo.dsp.baselines
import noise_drdo.dsp.nlms
import noise_drdo.dsp.impulse
import noise_drdo.metrics
import noise_drdo.eval
import noise_drdo.export
import noise_drdo.realtime


def test_version_defined() -> None:
    """Package exposes a semantic version string."""
    assert isinstance(noise_drdo.__version__, str)
    assert len(noise_drdo.__version__) > 0


def test_configs_load() -> None:
    """All Phase 0 YAML config files parse cleanly."""
    config_dir = Path(__file__).resolve().parent.parent / "configs"
    expected = [
        "default.yaml",
        "model_tiny.yaml",
        "model_base.yaml",
        "data.yaml",
        "train.yaml",
        "eval.yaml",
    ]
    for name in expected:
        path = config_dir / name
        assert path.exists(), f"Missing config: {path}"
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        assert isinstance(data, dict)

