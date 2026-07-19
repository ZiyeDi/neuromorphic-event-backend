"""Group-split-aware model training."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from neuromorphic_event_backend.features.feature_pipeline import feature_columns
from neuromorphic_event_backend.models.classical import (
    build_classical_model,
    model_score,
    parameter_count,
)
from neuromorphic_event_backend.models.thresholding import select_threshold


def train_classical_experiment(
    frame: pd.DataFrame,
    model_name: str,
    model_config: dict[str, Any],
    random_seed: int,
) -> dict[str, Any]:
    """Train on train groups, select threshold on validation, and score test once."""
    columns = feature_columns(frame)
    if not columns:
        raise ValueError("No numeric feature columns are available")
    train = frame["split"].eq("train")
    validation = frame["split"].eq("validation")
    test = frame["split"].eq("test")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_train = imputer.fit_transform(frame.loc[train, columns])
    x_validation = imputer.transform(frame.loc[validation, columns])
    x_test = imputer.transform(frame.loc[test, columns])
    y_train = frame.loc[train, "label"].to_numpy(dtype=int)
    y_validation = frame.loc[validation, "label"].to_numpy(dtype=int)
    y_test = frame.loc[test, "label"].to_numpy(dtype=int)
    model = build_classical_model(model_name, model_config, random_seed)
    unsupervised = model_name in {"isolation_forest", "one_class_svm", "robust_covariance"}
    start = time.perf_counter()
    if unsupervised:
        model.fit(x_train[y_train == 0])
    else:
        model.fit(x_train, y_train)
    training_seconds = time.perf_counter() - start
    validation_scores = model_score(model, x_validation, unsupervised)
    threshold = select_threshold(
        y_validation, validation_scores, model_config.get("threshold_metric", "f1")
    )
    inference_start = time.perf_counter()
    test_scores = model_score(model, x_test, unsupervised)
    inference_seconds = time.perf_counter() - inference_start
    return {
        "model": model,
        "imputer": imputer,
        "feature_columns": columns,
        "threshold": threshold,
        "test_labels": y_test,
        "test_scores": np.asarray(test_scores),
        "test_frame": frame.loc[test].copy(),
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "inference_latency_ms_per_window": inference_seconds / max(test.sum(), 1) * 1000,
        "input_dimension": len(columns),
        "parameter_count": parameter_count(model, len(columns)),
        "random_seed": random_seed,
    }
