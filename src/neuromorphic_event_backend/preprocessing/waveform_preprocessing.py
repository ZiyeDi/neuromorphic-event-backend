"""Waveform cleaning with traceable optional filtering."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import signal


def preprocess_waveform_segment(
    segment: pd.DataFrame,
    sample_rate_hz: float,
    config: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Validate, resample, detrend, and optionally filter one waveform segment."""
    options = config or {}
    required = ["timestamp_us", "out1_v", "out2_v"]
    if segment[required].isna().any().any():
        raise ValueError("Waveform segment contains missing core values")
    ordered = segment.sort_values("timestamp_us").drop_duplicates("timestamp_us")
    start, stop = ordered["timestamp_us"].iloc[[0, -1]].to_numpy(dtype=float)
    step = 1_000_000 / sample_rate_hz
    target_time = np.arange(start, stop + step / 2, step)
    result = pd.DataFrame({"timestamp_us": target_time})
    for column in ["vin_v", "out1_v", "out2_v"]:
        result[column] = np.interp(target_time, ordered["timestamp_us"], ordered[column])
        if options.get("remove_dc", True) and column.startswith("out"):
            result[column] = result[column] - result[column].mean()
    outputs = {"unfiltered": result.copy()}
    nyquist = sample_rate_hz / 2
    filtered = result.copy()
    lowpass = options.get("lowpass_hz")
    bandpass = options.get("bandpass_hz")
    if lowpass is not None:
        sos = signal.butter(4, float(lowpass) / nyquist, btype="lowpass", output="sos")
        for column in ["out1_v", "out2_v"]:
            filtered[column] = signal.sosfiltfilt(sos, filtered[column])
    if bandpass is not None:
        low, high = map(float, bandpass)
        sos = signal.butter(4, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
        for column in ["out1_v", "out2_v"]:
            filtered[column] = signal.sosfiltfilt(sos, filtered[column])
    if lowpass is not None or bandpass is not None:
        outputs["filtered"] = filtered
    return outputs


def detect_waveform_spikes(values: np.ndarray, z_threshold: float = 8.0) -> np.ndarray:
    """Flag robust-MAD outliers without silently removing them."""
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    if not np.isfinite(mad):
        return np.zeros(len(values), dtype=bool)
    if mad == 0:
        return values != median
    robust_z = 0.6745 * (values - median) / mad
    return np.abs(robust_z) > z_threshold


def align_channel_phase(out1: np.ndarray, out2: np.ndarray) -> tuple[np.ndarray, int]:
    """Align Out2 to Out1 using cross-correlation and report sample lag."""
    a = np.asarray(out1, dtype=float) - np.mean(out1)
    b = np.asarray(out2, dtype=float) - np.mean(out2)
    correlation = signal.correlate(a, b, mode="full")
    lags = signal.correlation_lags(len(a), len(b), mode="full")
    lag = int(lags[int(np.argmax(correlation))])
    return np.roll(np.asarray(out2), lag), lag
