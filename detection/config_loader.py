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
        "check_point": "auto",
        "polygon": [[0.55, 0.25], [0.95, 0.25], [0.95, 0.90], [0.55, 0.90]],
    },
    "incidents": {
        "confirm_frames": 3,
        "cooldown_seconds": 10,
        "save_snapshots": True,
        "snapshot_dir": "detection/snapshots",
    },
    "camera": {"max_failed_reads": 30, "image_delay_ms": 1500, "max_input_width": 1280},
    "tracking": {"enabled": True, "iou_threshold": 0.3, "max_missing_frames": 15},
    "alerts": {"min_level": "HIGH", "sound": True, "telegram": False, "min_seconds_between": 30},
    "live": {"enabled": True, "interval_seconds": 0.5, "max_width": 960},
    "machinery": {
        "enabled": True,
        "classes": ["Excavator", "wheel loader", "dump truck", "machinery", "truck",
                    "semi", "trailer", "truck and trailer", "bus", "vehicle"],
        "conf": 0.35,
        "distance_ratio": 0.5,
        "operator_overlap": 0.85,
    },
    "ai": {
        "enabled": False,                 # turned on by: python setup_ai.py
        "model": "gemini-flash-lite-latest",
        "verify_min_level": "LOW",        # verify every incident (rate-limited)
        "block_alerts_on_reject": True,   # no phone alert when the AI says "false alarm"
        "max_requests_per_minute": 10,    # stay inside the free quota
        "timeout_seconds": 45,
        "queue_size": 20,
    },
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


def save_zone_polygon(points, path=CONFIG_PATH):
    """
    Write a new restricted-zone polygon into config.yaml, keeping every
    other line (and the comments) unchanged.
    points: list of (x, y) in normalised 0-1 coordinates.
    """
    path = Path(path)
    polygon = "[" + ", ".join(f"[{x:.3f}, {y:.3f}]" for x, y in points) + "]"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    lines = text.splitlines()

    in_zone = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if line and not line[0].isspace():
            in_zone = stripped.startswith("restricted_zone:")
            continue
        if in_zone and stripped.startswith("polygon:"):
            indent = line[: len(line) - len(line.lstrip())]
            lines[i] = f"{indent}polygon: {polygon}"
            break
    else:
        if not any(l.startswith("restricted_zone:") for l in lines):
            lines += ["", "restricted_zone:", "  name: RESTRICTED ZONE"]
        index = next(i for i, l in enumerate(lines) if l.startswith("restricted_zone:"))
        lines.insert(index + 1, f"  polygon: {polygon}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return polygon
