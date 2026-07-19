"""Validation-only threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def select_threshold(y_validation: np.ndarray, scores: np.ndarray, metric: str = "f1") -> float:
    """Choose a threshold using validation labels only."""
    labels = np.asarray(y_validation, dtype=int)
    values = np.asarray(scores, dtype=float)
    if len(np.unique(labels)) < 2:
        raise ValueError("Validation set must contain both classes for threshold selection")
    if metric != "f1":
        raise ValueError(f"Unsupported threshold metric: {metric}")
    candidates = np.unique(np.quantile(values, np.linspace(0.01, 0.99, 99)))
    qualities = [f1_score(labels, values >= threshold, zero_division=0) for threshold in candidates]
    return float(candidates[int(np.argmax(qualities))])
