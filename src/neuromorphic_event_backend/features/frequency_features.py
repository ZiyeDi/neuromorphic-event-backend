"""Frequency-domain waveform features."""

from __future__ import annotations

import numpy as np

FREQUENCY_FEATURE_NAMES = [
    "dominant_frequency",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_entropy",
    "low_band_power",
    "mid_band_power",
    "high_band_power",
    "harmonic_ratio",
]


def extract_frequency_features(
    values: np.ndarray,
    sample_rate_hz: float,
    bands: dict[str, list[float]] | dict[str, tuple[float, float]],
) -> dict[str, float]:
    """Extract configurable spectral descriptors."""
    x = np.asarray(values, dtype=float)
    if len(x) < 8 or not np.all(np.isfinite(x)):
        return {name: np.nan for name in FREQUENCY_FEATURE_NAMES}
    x = x - np.mean(x)
    frequencies = np.fft.rfftfreq(len(x), d=1 / sample_rate_hz)
    power = np.abs(np.fft.rfft(x)) ** 2
    if len(power):
        power[0] = 0
    total = float(power.sum())
    if total <= 0:
        return {name: 0.0 for name in FREQUENCY_FEATURE_NAMES}
    probability = power / total
    dominant_index = int(np.argmax(power))
    centroid = float(np.sum(frequencies * probability))
    bandwidth = float(np.sqrt(np.sum(((frequencies - centroid) ** 2) * probability)))

    def band_power(name: str) -> float:
        low, high = bands.get(name, (0, sample_rate_hz / 2))
        mask = (frequencies >= low) & (frequencies < high)
        return float(power[mask].sum())

    dominant_frequency = float(frequencies[dominant_index])
    harmonic_frequency = 2 * dominant_frequency
    harmonic_index = int(np.argmin(np.abs(frequencies - harmonic_frequency)))
    return {
        "dominant_frequency": dominant_frequency,
        "spectral_centroid": centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_entropy": float(
            -np.sum(probability[probability > 0] * np.log2(probability[probability > 0]))
        ),
        "low_band_power": band_power("low"),
        "mid_band_power": band_power("mid"),
        "high_band_power": band_power("high"),
        "harmonic_ratio": float(power[harmonic_index] / max(power[dominant_index], 1e-12)),
    }
