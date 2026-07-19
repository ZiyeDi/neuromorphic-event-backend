"""Configuration loading and reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping and retain its absolute source path."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    config["_config_path"] = str(config_path)
    return config


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    """Write a human-readable YAML file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = {key: value for key, value in data.items() if not key.startswith("_")}
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(clean, handle, sort_keys=False, allow_unicode=True)


def set_random_seed(seed: int) -> None:
    """Seed Python, NumPy, and Torch when available."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def config_digest(config: dict[str, Any]) -> str:
    """Return a stable SHA-256 digest for a resolved configuration."""
    clean = {key: value for key, value in config.items() if not key.startswith("_")}
    payload = json.dumps(clean, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
