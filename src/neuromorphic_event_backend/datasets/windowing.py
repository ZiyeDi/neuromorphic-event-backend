"""Leakage-aware time and event-count windowing."""

from __future__ import annotations

import numpy as np
import pandas as pd


def fixed_time_windows(
    recordings: pd.DataFrame,
    window_size_ms: float,
    stride_ms: float,
) -> pd.DataFrame:
    """Create deterministic windows that never cross recording boundaries."""
    window_us = int(window_size_ms * 1000)
    stride_us = int(stride_ms * 1000)
    if window_us <= 0 or stride_us <= 0:
        raise ValueError("Window size and stride must be positive")
    rows: list[dict[str, object]] = []
    window_id = 0
    for recording in recordings.itertuples(index=False):
        for start in range(0, max(int(recording.duration_us) - window_us + 1, 1), stride_us):
            end = start + window_us
            anomaly_start = getattr(recording, "anomaly_start_us", np.nan)
            label = int(np.isfinite(anomaly_start) and end > float(anomaly_start))
            rows.append(
                {
                    "window_id": window_id,
                    "sample_id": recording.sample_id,
                    "run_id": recording.run_id,
                    "recording_id": recording.recording_id,
                    "start_us": start,
                    "end_us": end,
                    "label": label,
                    "anomaly_type": recording.anomaly_type if label else "normal",
                    "data_source": recording.data_source,
                    "is_synthetic": bool(recording.is_synthetic),
                }
            )
            window_id += 1
    return pd.DataFrame(rows)


def fixed_event_count_windows(events: pd.DataFrame, event_count: int) -> pd.DataFrame:
    """Create non-overlapping fixed-event-count windows within each recording."""
    if event_count <= 0:
        raise ValueError("event_count must be positive")
    rows: list[dict[str, object]] = []
    window_id = 0
    for recording_id, group in events.groupby("recording_id", sort=False):
        ordered = group.sort_values("timestamp_us")
        for left in range(0, len(ordered), event_count):
            part = ordered.iloc[left : left + event_count]
            if part.empty:
                continue
            rows.append(
                {
                    "window_id": window_id,
                    "recording_id": recording_id,
                    "run_id": part["run_id"].iloc[0],
                    "start_us": int(part["timestamp_us"].iloc[0]),
                    "end_us": int(part["timestamp_us"].iloc[-1]) + 1,
                    "event_count": len(part),
                    "label": int(part["label"].max()),
                    "anomaly_type": part.loc[part["label"].idxmax(), "anomaly_type"]
                    if part["label"].max()
                    else "normal",
                }
            )
            window_id += 1
    return pd.DataFrame(rows)


def slice_window(frame: pd.DataFrame, window: pd.Series | object) -> pd.DataFrame:
    """Select one recording-local half-open time window."""
    recording_id = getattr(window, "recording_id", None) or window["recording_id"]
    start_us = getattr(window, "start_us", None)
    start_us = window["start_us"] if start_us is None else start_us
    end_us = getattr(window, "end_us", None)
    end_us = window["end_us"] if end_us is None else end_us
    mask = (
        frame["recording_id"].eq(recording_id)
        & frame["timestamp_us"].ge(start_us)
        & frame["timestamp_us"].lt(end_us)
    )
    return frame.loc[mask]
