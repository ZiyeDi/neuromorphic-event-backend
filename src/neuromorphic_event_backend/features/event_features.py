"""Label-independent event-window features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import entropy

EVENT_FEATURE_NAMES = [
    "event_count",
    "positive_event_count",
    "negative_event_count",
    "polarity_ratio",
    "event_rate",
    "mean_inter_event_interval",
    "std_inter_event_interval",
    "coefficient_of_variation_iei",
    "active_pixel_ratio",
    "spatial_centroid_x",
    "spatial_centroid_y",
    "spatial_variance_x",
    "spatial_variance_y",
    "spatial_entropy",
    "temporal_entropy",
    "burstiness",
    "max_event_rate",
    "event_rate_slope",
]


def _safe_entropy(counts: np.ndarray) -> float:
    counts = counts[counts > 0]
    return float(entropy(counts, base=2)) if len(counts) else 0.0


def extract_event_features(
    events: pd.DataFrame,
    start_us: float,
    end_us: float,
    resolution: tuple[int, int],
) -> dict[str, float]:
    """Extract descriptive event statistics from one half-open time window."""
    width, height = resolution
    duration_s = max((end_us - start_us) / 1_000_000, 1e-12)
    if events.empty:
        return {name: 0.0 for name in EVENT_FEATURE_NAMES}
    timestamps = np.sort(events["timestamp_us"].to_numpy(dtype=float))
    intervals = np.diff(timestamps)
    positive = int(events["polarity"].eq(1).sum())
    negative = int(events["polarity"].eq(-1).sum())
    mean_interval = float(np.mean(intervals)) if len(intervals) else 0.0
    std_interval = float(np.std(intervals)) if len(intervals) else 0.0
    temporal_counts, _ = np.histogram(timestamps, bins=10, range=(start_us, end_us))
    spatial_counts, _, _ = np.histogram2d(
        events["y"], events["x"], bins=(8, 8), range=((0, height), (0, width))
    )
    time_centers = np.linspace(0, duration_s, len(temporal_counts), endpoint=False)
    slope = float(np.polyfit(time_centers, temporal_counts / max(duration_s / 10, 1e-12), 1)[0])
    denominator = std_interval + mean_interval
    return {
        "event_count": float(len(events)),
        "positive_event_count": float(positive),
        "negative_event_count": float(negative),
        "polarity_ratio": float(positive / max(negative, 1)),
        "event_rate": float(len(events) / duration_s),
        "mean_inter_event_interval": mean_interval,
        "std_inter_event_interval": std_interval,
        "coefficient_of_variation_iei": float(std_interval / mean_interval)
        if mean_interval
        else 0.0,
        "active_pixel_ratio": float(
            events[["x", "y"]].drop_duplicates().shape[0] / (width * height)
        ),
        "spatial_centroid_x": float(events["x"].mean()),
        "spatial_centroid_y": float(events["y"].mean()),
        "spatial_variance_x": float(events["x"].var(ddof=0)),
        "spatial_variance_y": float(events["y"].var(ddof=0)),
        "spatial_entropy": _safe_entropy(spatial_counts.ravel()),
        "temporal_entropy": _safe_entropy(temporal_counts),
        "burstiness": float((std_interval - mean_interval) / denominator) if denominator else 0.0,
        "max_event_rate": float(temporal_counts.max() / max(duration_s / 10, 1e-12)),
        "event_rate_slope": slope,
    }


def raw_event_embedding(
    events: pd.DataFrame,
    start_us: float,
    end_us: float,
    resolution: tuple[int, int],
    spatial_bins: int = 4,
    temporal_bins: int = 8,
) -> dict[str, float]:
    """Produce a fixed-dimensional coarse event tensor baseline."""
    width, height = resolution
    values: dict[str, float] = {}
    for polarity_name, polarity in [("positive", 1), ("negative", -1)]:
        selected = events.loc[events["polarity"].eq(polarity)]
        histogram, _, _ = np.histogram2d(
            selected["y"],
            selected["x"],
            bins=(spatial_bins, spatial_bins),
            range=((0, height), (0, width)),
        )
        total = max(histogram.sum(), 1)
        for index, value in enumerate((histogram / total).ravel()):
            values[f"raw_{polarity_name}_spatial_{index}"] = float(value)
    temporal, _ = np.histogram(events["timestamp_us"], bins=temporal_bins, range=(start_us, end_us))
    total_temporal = max(temporal.sum(), 1)
    for index, value in enumerate(temporal / total_temporal):
        values[f"raw_temporal_{index}"] = float(value)
    return values
