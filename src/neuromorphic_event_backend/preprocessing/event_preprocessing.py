"""Event stream cleaning and tensor representations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuromorphic_event_backend.schemas import validate_events


def preprocess_events(
    events: pd.DataFrame,
    resolution: tuple[int, int],
    reset_timestamps: bool = True,
    background_filter_us: int | None = None,
) -> pd.DataFrame:
    """Sort, deduplicate, validate, normalize polarity, and optionally denoise events."""
    cleaned = validate_events(events, resolution)
    cleaned = cleaned.drop_duplicates(
        subset=["recording_id", "timestamp_us", "x", "y", "polarity"], keep="first"
    ).reset_index(drop=True)
    if background_filter_us is not None and background_filter_us > 0:
        keep = np.zeros(len(cleaned), dtype=bool)
        for _, group in cleaned.groupby("recording_id", sort=False):
            last_seen: dict[tuple[int, int], int] = {}
            for index, row in group.iterrows():
                timestamp = int(row["timestamp_us"])
                supported = False
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        previous = last_seen.get((int(row["x"]) + dx, int(row["y"]) + dy))
                        if previous is not None and timestamp - previous <= background_filter_us:
                            supported = True
                keep[index] = supported
                last_seen[(int(row["x"]), int(row["y"]))] = timestamp
        cleaned = cleaned.loc[keep].reset_index(drop=True)
    if reset_timestamps and not cleaned.empty:
        cleaned["timestamp_us"] = cleaned["timestamp_us"] - cleaned.groupby("recording_id")[
            "timestamp_us"
        ].transform("min")
    return cleaned


def event_frame(events: pd.DataFrame, resolution: tuple[int, int]) -> np.ndarray:
    """Accumulate signed events into a height-by-width frame."""
    width, height = resolution
    frame = np.zeros((height, width), dtype=np.float32)
    if not events.empty:
        np.add.at(
            frame, (events["y"].to_numpy(), events["x"].to_numpy()), events["polarity"].to_numpy()
        )
    return frame


def voxel_grid(events: pd.DataFrame, resolution: tuple[int, int], bins: int = 5) -> np.ndarray:
    """Build a polarity-weighted temporal voxel grid."""
    if bins <= 0:
        raise ValueError("bins must be positive")
    width, height = resolution
    grid = np.zeros((bins, height, width), dtype=np.float32)
    if events.empty:
        return grid
    times = events["timestamp_us"].to_numpy(dtype=float)
    span = max(times.max() - times.min(), 1)
    positions = np.clip(
        ((times - times.min()) / span * (bins - 1)).round().astype(int), 0, bins - 1
    )
    np.add.at(
        grid,
        (positions, events["y"].to_numpy(), events["x"].to_numpy()),
        events["polarity"].to_numpy(),
    )
    return grid


def time_surface(
    events: pd.DataFrame, resolution: tuple[int, int], decay_us: float = 10_000
) -> np.ndarray:
    """Return an exponentially decayed last-event time surface."""
    width, height = resolution
    surface = np.zeros((height, width), dtype=np.float32)
    if events.empty:
        return surface
    latest = float(events["timestamp_us"].max())
    last_time = np.full((height, width), -np.inf)
    for row in events.itertuples(index=False):
        last_time[int(row.y), int(row.x)] = float(row.timestamp_us)
    finite = np.isfinite(last_time)
    surface[finite] = np.exp(-(latest - last_time[finite]) / max(decay_us, 1.0))
    return surface
