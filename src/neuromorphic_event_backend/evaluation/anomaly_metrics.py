"""Imbalance-aware anomaly detection metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def anomaly_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    observation_minutes: float | None = None,
) -> dict[str, float]:
    """Compute classification and operating-point metrics."""
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    predicted = (s >= threshold).astype(int)
    true_negative = int(((y == 0) & (predicted == 0)).sum())
    false_positive = int(((y == 0) & (predicted == 1)).sum())
    specificity = true_negative / max(true_negative + false_positive, 1)
    if len(np.unique(y)) >= 2:
        fpr, tpr, _ = roc_curve(y, s)
        recall_1 = float(np.interp(0.01, fpr, tpr))
        recall_5 = float(np.interp(0.05, fpr, tpr))
        auroc = float(roc_auc_score(y, s))
        auprc = float(average_precision_score(y, s))
    else:
        recall_1 = recall_5 = auroc = auprc = np.nan
    return {
        "auroc": auroc,
        "auprc": auprc,
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "mcc": float(matthews_corrcoef(y, predicted)),
        "recall_at_1_percent_fpr": recall_1,
        "recall_at_5_percent_fpr": recall_5,
        "false_alarms_per_minute": float(false_positive / observation_minutes)
        if observation_minutes
        else np.nan,
    }


def detection_delays_ms(
    window_end_us: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    anomaly_start_us: np.ndarray,
) -> np.ndarray:
    """Calculate first-detection delay for each provided anomaly episode."""
    detected = (scores >= threshold) & (labels == 1)
    delays = (window_end_us[detected] - anomaly_start_us[detected]) / 1000
    return np.maximum(delays, 0)
