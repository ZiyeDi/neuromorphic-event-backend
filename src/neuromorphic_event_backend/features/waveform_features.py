"""Single-channel time-domain waveform features."""

from __future__ import annotations

import numpy as np
from scipy import signal, stats
from scipy.integrate import trapezoid

TIME_FEATURE_NAMES = [
    "mean",
    "std",
    "variance",
    "rms",
    "peak_to_peak",
    "median",
    "mad",
    "skewness",
    "kurtosis",
    "zero_crossing_rate",
    "peak_count",
    "mean_peak_interval",
    "std_peak_interval",
    "mean_peak_prominence",
    "rise_time",
    "fall_time",
    "signal_energy",
    "line_length",
]


def extract_waveform_features(values: np.ndarray, sample_rate_hz: float) -> dict[str, float]:
    """Extract robust time-domain features from one signal channel."""
    x = np.asarray(values, dtype=float)
    if len(x) < 3 or not np.all(np.isfinite(x)):
        return {name: np.nan for name in TIME_FEATURE_NAMES}
    prominence = max(float(np.std(x)) * 0.3, 1e-12)
    peaks, properties = signal.find_peaks(x, prominence=prominence)
    peak_intervals = np.diff(peaks) / sample_rate_hz if len(peaks) > 1 else np.array([])
    low, high = np.percentile(x, [10, 90])
    above_low = np.flatnonzero(x >= low)
    above_high = np.flatnonzero(x >= high)
    below_high = np.flatnonzero(x[::-1] <= high)
    below_low = np.flatnonzero(x[::-1] <= low)
    rise = (
        (above_high[0] - above_low[0]) / sample_rate_hz
        if len(above_low) and len(above_high)
        else np.nan
    )
    fall = (
        (below_low[0] - below_high[0]) / sample_rate_hz
        if len(below_low) and len(below_high)
        else np.nan
    )
    centered = x - np.mean(x)
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "variance": float(np.var(x)),
        "rms": float(np.sqrt(np.mean(x**2))),
        "peak_to_peak": float(np.ptp(x)),
        "median": float(np.median(x)),
        "mad": float(np.median(np.abs(x - np.median(x)))),
        "skewness": float(stats.skew(x, bias=False)),
        "kurtosis": float(stats.kurtosis(x, bias=False)),
        "zero_crossing_rate": float(np.mean(centered[:-1] * centered[1:] < 0)),
        "peak_count": float(len(peaks)),
        "mean_peak_interval": float(np.mean(peak_intervals)) if len(peak_intervals) else np.nan,
        "std_peak_interval": float(np.std(peak_intervals)) if len(peak_intervals) else np.nan,
        "mean_peak_prominence": float(np.mean(properties["prominences"])) if len(peaks) else 0.0,
        "rise_time": float(rise),
        "fall_time": float(fall),
        "signal_energy": float(trapezoid(x**2, dx=1 / sample_rate_hz)),
        "line_length": float(np.sum(np.abs(np.diff(x)))),
    }
