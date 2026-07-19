"""Performance-compression and performance-latency trade-off plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from neuromorphic_event_backend.visualization.event_plots import _save


def plot_pareto(summary: pd.DataFrame, output_dir: Path, formats: list[str], dpi: int) -> None:
    """Plot AUPRC against measured software latency and configured payload compression."""
    for x_column, x_label, filename in [
        ("compression_ratio", "Compression ratio (raw/transmitted)", "auprc_vs_compression"),
        ("inference_latency_ms_per_window", "Inference latency (ms/window)", "auprc_vs_latency"),
    ]:
        fig, axis = plt.subplots(figsize=(6, 4.5))
        for row in summary.itertuples(index=False):
            axis.scatter(getattr(row, x_column), row.auprc, s=55)
            axis.annotate(
                row.representation,
                (getattr(row, x_column), row.auprc),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
            )
        axis.set(xlabel=x_label, ylabel="Test AUPRC", title="Synthetic demonstration trade-off")
        _save(fig, output_dir / filename, formats, dpi)
