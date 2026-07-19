"""Standalone training for a prepared representation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from neuromorphic_event_backend.models.serialization import save_model_bundle
from neuromorphic_event_backend.models.training import train_classical_experiment


def train_prepared_representation(
    feature_path: str | Path,
    representation: str,
    config: dict[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    """Train one model from a prepared, already group-split feature table."""
    frame = pd.read_parquet(feature_path)
    model_name = next(iter(config.get("models", {"logistic_regression": {}})))
    result = train_classical_experiment(
        frame, model_name, config, int(config.get("random_seed", 42))
    )
    bundle = {
        key: result[key]
        for key in ["model", "imputer", "feature_columns", "threshold", "random_seed"]
    }
    bundle.update({"representation": representation, "model_name": model_name})
    save_model_bundle(bundle, output_path)
    return result
