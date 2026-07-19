"""Waveform-derived dynamical regime support classifier."""

from __future__ import annotations

import numpy as np


def classify_regime_from_features(features: dict[str, float]) -> str:
    """Classify a regime from waveform statistics only, never voltage ranges."""
    amplitude = float(features.get("out1_peak_to_peak", np.nan))
    spectral_entropy = float(features.get("out1_spectral_entropy", np.nan))
    permutation_entropy = float(features.get("out1_permutation_entropy", np.nan))
    harmonic_ratio = float(features.get("out1_harmonic_ratio", np.nan))
    if not all(np.isfinite([amplitude, spectral_entropy, permutation_entropy, harmonic_ratio])):
        return "unknown"
    if amplitude < 0.05:
        return "stable"
    if permutation_entropy < 0.45 and spectral_entropy < 2.0:
        return "periodic"
    if harmonic_ratio > 0.25 and permutation_entropy < 0.65:
        return "bifurcation"
    if permutation_entropy < 0.8:
        return "weak_chaos"
    return "strong_chaos"
