from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any

import yaml


# Packaged (PyInstaller): a writable per-user folder holding config/, models/ and data/, seeded
# from the bundle by scripts/visimove_app.py. From source: the repository.
PROJECT_ROOT = (
    Path(os.environ.get("LOCALAPPDATA", Path.home())) / "VisiMove" / "app"
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[2]
)


def load_yaml(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config file: {resolved}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(*paths: str | Path) -> dict[str, Any]:
    config: dict[str, Any] = {}
    for path in paths:
        config = deep_merge(config, load_yaml(path))
    # Settings saved by the control window; only set for the processes it launches.
    user_config = os.environ.get("VISIMOVE_USER_CONFIG")
    if user_config and Path(user_config).exists():
        config = deep_merge(config, load_yaml(user_config))
    return config

