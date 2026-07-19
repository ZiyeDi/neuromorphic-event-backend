"""Feature-family and representation ablation summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def summarize_ablation(metrics_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    """Summarize matched-model event-only, circuit-only, and fusion results."""
    metrics = pd.read_csv(metrics_path)
    summary = metrics.groupby(["representation", "model"], as_index=False).agg(
        auprc_mean=("auprc", "mean"),
        auprc_std=("auprc", "std"),
        latency_mean_ms=("inference_latency_ms_per_window", "mean"),
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(target, index=False)
    return summary
