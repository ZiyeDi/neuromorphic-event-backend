"""Out1/Out2 coupling and synchronization features."""

from __future__ import annotations

import numpy as np
from scipy import signal
from sklearn.metrics import mutual_info_score

COUPLING_FEATURE_NAMES = [
    "out1_out2_correlation",
    "cross_correlation_peak",
    "cross_correlation_lag",
    "phase_difference",
    "phase_locking_value",
    "amplitude_ratio",
    "frequency_ratio",
    "mutual_information",
    "synchronization_index",
]


def extract_coupling_features(
    out1: np.ndarray, out2: np.ndarray, sample_rate_hz: float
) -> dict[str, float]:
    """Extract linear, phase, frequency, and information coupling features."""
    x = np.asarray(out1, dtype=float)
    y = np.asarray(out2, dtype=float)
    if len(x) < 8 or len(x) != len(y) or np.std(x) == 0 or np.std(y) == 0:
        return {name: np.nan for name in COUPLING_FEATURE_NAMES}
    x_centered, y_centered = x - np.mean(x), y - np.mean(y)
    correlation = signal.correlate(x_centered, y_centered, mode="full")
    normalization = np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    correlation = correlation / max(normalization, 1e-12)
    lags = signal.correlation_lags(len(x), len(y), mode="full")
    peak_index = int(np.argmax(np.abs(correlation)))
    phase_x = np.unwrap(np.angle(signal.hilbert(x_centered)))
    phase_y = np.unwrap(np.angle(signal.hilbert(y_centered)))
    phase_delta = phase_x - phase_y
    frequencies = np.fft.rfftfreq(len(x), d=1 / sample_rate_hz)
    fx = frequencies[int(np.argmax(np.abs(np.fft.rfft(x_centered))[1:]) + 1)]
    fy = frequencies[int(np.argmax(np.abs(np.fft.rfft(y_centered))[1:]) + 1)]
    x_bins = np.digitize(x, np.quantile(x, np.linspace(0, 1, 9))[1:-1])
    y_bins = np.digitize(y, np.quantile(y, np.linspace(0, 1, 9))[1:-1])
    plv = float(np.abs(np.mean(np.exp(1j * phase_delta))))
    return {
        "out1_out2_correlation": float(np.corrcoef(x, y)[0, 1]),
        "cross_correlation_peak": float(correlation[peak_index]),
        "cross_correlation_lag": float(lags[peak_index] / sample_rate_hz),
        "phase_difference": float(np.angle(np.mean(np.exp(1j * phase_delta)))),
        "phase_locking_value": plv,
        "amplitude_ratio": float(np.std(x) / max(np.std(y), 1e-12)),
        "frequency_ratio": float(fx / max(fy, 1e-12)),
        "mutual_information": float(mutual_info_score(x_bins, y_bins)),
        "synchronization_index": plv * abs(float(np.corrcoef(x, y)[0, 1])),
    }
