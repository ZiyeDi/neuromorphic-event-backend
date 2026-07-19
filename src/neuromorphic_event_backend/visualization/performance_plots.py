"""Anomaly model performance figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from neuromorphic_event_backend.visualization.event_plots import _save


def plot_curves(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    output_dir: Path,
    formats: list[str],
    dpi: int,
) -> None:
    """Plot PR, ROC, confusion matrix, and calibration curves."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    fig, axis = plt.subplots(figsize=(5, 4.2))
    axis.plot(recall, precision, color="#805ad5")
    axis.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    _save(fig, output_dir / "pr_curve", formats, dpi)
    fpr, tpr, _ = roc_curve(labels, scores)
    fig, axis = plt.subplots(figsize=(5, 4.2))
    axis.plot(fpr, tpr, color="#2b6cb0")
    axis.plot([0, 1], [0, 1], linestyle="--", color="0.6")
    axis.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    _save(fig, output_dir / "roc_curve", formats, dpi)
    matrix = confusion_matrix(labels, scores >= threshold)
    fig, axis = plt.subplots(figsize=(4.5, 4))
    image = axis.imshow(matrix, cmap="Purples")
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, str(value), ha="center", va="center")
    axis.set(
        xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="True", title="Confusion matrix"
    )
    fig.colorbar(image, ax=axis, fraction=0.046)
    _save(fig, output_dir / "confusion_matrix", formats, dpi)
    probability = 1 / (1 + np.exp(-(scores - np.median(scores)) / max(np.std(scores), 1e-12)))
    observed, predicted = calibration_curve(labels, probability, n_bins=8, strategy="quantile")
    fig, axis = plt.subplots(figsize=(5, 4.2))
    axis.plot(predicted, observed, marker="o")
    axis.plot([0, 1], [0, 1], linestyle="--", color="0.6")
    axis.set(
        xlabel="Mean predicted probability",
        ylabel="Observed anomaly fraction",
        title="Calibration diagnostic",
    )
    _save(fig, output_dir / "calibration_curve", formats, dpi)


def plot_latency(latencies_ms: np.ndarray, output_base: Path, formats: list[str], dpi: int) -> None:
    """Plot measured backend inference latency distribution."""
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.hist(
        latencies_ms,
        bins=min(30, max(len(latencies_ms) // 2, 5)),
        color="#319795",
        edgecolor="white",
    )
    axis.set(
        xlabel="Inference latency (ms/window)", ylabel="Count", title="Backend inference latency"
    )
    _save(fig, output_base, formats, dpi)


def plot_representation_metrics(
    metrics: pd.DataFrame, output_base: Path, formats: list[str], dpi: int
) -> None:
    """Plot mean AUPRC with seed-level variation by representation."""
    summary = metrics.groupby("representation")["auprc"].agg(["mean", "std"]).sort_values("mean")
    fig, axis = plt.subplots(figsize=(7, 4.5))
    axis.barh(
        summary.index, summary["mean"], xerr=summary["std"].fillna(0), color="#667eea", alpha=0.85
    )
    axis.set(
        xlabel="Test AUPRC (mean ± SD across seeds)",
        ylabel="Representation",
        title="Matched-classifier representation comparison",
    )
    _save(fig, output_base, formats, dpi)
