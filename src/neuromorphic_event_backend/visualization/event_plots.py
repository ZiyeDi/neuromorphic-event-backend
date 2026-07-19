"""Event stream figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save(fig: plt.Figure, base: Path, formats: list[str], dpi: int) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        fig.savefig(base.with_suffix(f".{extension}"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_event_raster(
    events: pd.DataFrame, output_base: Path, formats: list[str], dpi: int
) -> None:
    """Plot event x-coordinate and polarity over time."""
    fig, axis = plt.subplots(figsize=(8, 3.8))
    colors = events["polarity"].map({-1: "#2b6cb0", 1: "#c53030"})
    axis.scatter(events["timestamp_us"] / 1000, events["x"], c=colors, s=3, alpha=0.6)
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel("Event x-coordinate (pixel)")
    axis.set_title("Synthetic event raster (red: ON, blue: OFF)")
    _save(fig, output_base, formats, dpi)


def plot_event_count(
    events: pd.DataFrame, output_base: Path, formats: list[str], dpi: int, bin_ms: float = 10
) -> None:
    """Plot event count versus time."""
    bins = (events["timestamp_us"] // int(bin_ms * 1000)).astype(int)
    counts = events.groupby(bins).size()
    fig, axis = plt.subplots(figsize=(8, 3.8))
    axis.plot(counts.index * bin_ms, counts.values, color="#5a3d8a", linewidth=1.5)
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel(f"Events per {bin_ms:g} ms")
    axis.set_title("Synthetic event activity")
    _save(fig, output_base, formats, dpi)
