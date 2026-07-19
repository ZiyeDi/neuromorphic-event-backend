"""Event/waveform timestamp alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd


def synchronize_by_offset(
    events: pd.DataFrame,
    waveforms: pd.DataFrame,
    sync_offset_us: float,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Apply an explicit event-to-waveform offset without modifying raw inputs."""
    aligned_events = events.copy()
    aligned_waveforms = waveforms.copy()
    aligned_waveforms["timestamp_us"] = aligned_waveforms["timestamp_us"] + sync_offset_us
    return aligned_events, aligned_waveforms, abs(float(sync_offset_us))


def synchronize_by_triggers(
    events: pd.DataFrame,
    waveforms: pd.DataFrame,
    event_trigger_us: float,
    waveform_trigger_us: float,
    tolerance_us: float,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Align common triggers and fail when residual error exceeds tolerance."""
    offset = float(event_trigger_us - waveform_trigger_us)
    aligned_events, aligned_waveforms, _ = synchronize_by_offset(events, waveforms, offset)
    event_start = float(aligned_events["timestamp_us"].min())
    waveform_start = float(aligned_waveforms["timestamp_us"].min())
    residual = abs(event_start - waveform_start)
    if not np.isfinite(residual) or residual > tolerance_us:
        raise ValueError(
            f"Synchronization failed: residual {residual:.3f} us exceeds tolerance {tolerance_us:.3f} us"
        )
    return aligned_events, aligned_waveforms, residual
