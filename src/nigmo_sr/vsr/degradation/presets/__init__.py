"""Video degradation preset data (plain literal dicts, edited in place by the Video Script Lab)."""
from importlib import resources
from pathlib import Path


def _path(name: str) -> Path:
    return Path(str(resources.files(__name__) / name))


def training_presets_path() -> Path:
    """``training.py``: step-list presets sampled per clip by the video pipeline."""
    return _path("training.py")


def lab_scripts_path() -> Path:
    """``lab_scripts.py``: video filter scripts saved from the Video Script Lab."""
    return _path("lab_scripts.py")


def load_training_presets() -> dict:
    from .training import PRESETS
    return PRESETS


def load_lab_scripts() -> dict:
    from .lab_scripts import APP_PRESETS
    return APP_PRESETS
