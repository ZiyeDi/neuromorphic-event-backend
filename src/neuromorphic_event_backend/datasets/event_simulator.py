"""Minimal contrast-threshold event camera simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd


def frames_to_events(
    frames: np.ndarray,
    timestamps_us: np.ndarray,
    contrast_threshold: float,
    rng: np.random.Generator,
    timestamp_jitter_us: float = 0.0,
    background_activity_rate: float = 0.0,
) -> pd.DataFrame:
    """Emit events when log-intensity change crosses a contrast threshold."""
    if frames.ndim != 3 or len(frames) != len(timestamps_us):
        raise ValueError("frames must have shape [time, height, width]")
    if contrast_threshold <= 0:
        raise ValueError("contrast_threshold must be positive")
    log_frames = np.log(np.clip(frames, 1e-4, None))
    difference = np.diff(log_frames, axis=0)
    records: list[pd.DataFrame] = []
    height, width = frames.shape[1:]
    for index, delta in enumerate(difference, start=1):
        positive_y, positive_x = np.where(delta >= contrast_threshold)
        negative_y, negative_x = np.where(delta <= -contrast_threshold)
        count = len(positive_x) + len(negative_x)
        if count:
            jitter = rng.normal(0, timestamp_jitter_us, size=count).round().astype(np.int64)
            event_time = np.maximum(int(timestamps_us[index]) + jitter, 0)
            records.append(
                pd.DataFrame(
                    {
                        "timestamp_us": event_time,
                        "x": np.concatenate([positive_x, negative_x]),
                        "y": np.concatenate([positive_y, negative_y]),
                        "polarity": np.concatenate(
                            [
                                np.ones(len(positive_x), dtype=np.int8),
                                -np.ones(len(negative_x), dtype=np.int8),
                            ]
                        ),
                    }
                )
            )
        background_count = int(rng.poisson(background_activity_rate * width * height))
        if background_count:
            records.append(
                pd.DataFrame(
                    {
                        "timestamp_us": np.full(
                            background_count, timestamps_us[index], dtype=np.int64
                        ),
                        "x": rng.integers(0, width, background_count),
                        "y": rng.integers(0, height, background_count),
                        "polarity": rng.choice([-1, 1], background_count),
                    }
                )
            )
    if not records:
        return pd.DataFrame(columns=["timestamp_us", "x", "y", "polarity"])
    return (
        pd.concat(records, ignore_index=True)
        .sort_values("timestamp_us", kind="stable")
        .reset_index(drop=True)
    )
