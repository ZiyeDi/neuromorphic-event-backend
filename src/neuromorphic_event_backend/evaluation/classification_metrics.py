"""Multiclass dynamical-regime metrics."""

from __future__ import annotations

from typing import Any

from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score


def regime_metrics(labels: list[str], predicted: list[str]) -> dict[str, Any]:
    """Return macro metrics and per-class recall."""
    classes = sorted(set(labels) | set(predicted))
    return {
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=classes).tolist(),
        "classes": classes,
        "per_class_recall": dict(
            zip(
                classes,
                recall_score(labels, predicted, labels=classes, average=None, zero_division=0),
                strict=True,
            )
        ),
    }
