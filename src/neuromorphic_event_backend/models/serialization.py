"""Model bundle persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib


def save_model_bundle(bundle: dict[str, Any], path: str | Path) -> None:
    """Persist model, preprocessing state, features, threshold, and config."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target)


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    """Load a versioned model bundle."""
    return joblib.load(Path(path))
