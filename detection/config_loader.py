"""Load config.yaml from the project root, with safe defaults."""

from copy import deepcopy
from pathlib import Path

import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_DIR / "config.yaml"

DEFAULTS = {
    "model": {
        "ppe_weights": "runs/ppe/safety_model/weights/best.pt",
        "person_conf": 0.35,
        "ppe_conf": 0.30,
        "imgsz": 640,
    },
    "required_ppe": ["hardhat", "vest"],
    "restricted_zone": {
        "name": "RESTRICTED ZONE",
        "polygon": [[0.55, 0.25], [0.95, 0.25], [0.95, 0.90], [0.55, 0.90]],
    },
    "incidents": {
        "confirm_frames": 3,
        "cooldown_seconds": 10,
        "save_snapshots": True,
        "snapshot_dir": "detection/snapshots",
    },
    "camera": {"max_failed_reads": 30, "image_delay_ms": 1500},
}


def _merge(base, override):
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path=CONFIG_PATH):
    config = deepcopy(DEFAULTS)
    path = Path(path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as handle:
            _merge(config, yaml.safe_load(handle) or {})
    return config


def project_path(relative):
    """Turn a path from config.yaml into an absolute path."""
    path = Path(relative)
    return path if path.is_absolute() else PROJECT_DIR / path
