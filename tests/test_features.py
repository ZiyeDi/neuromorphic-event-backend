from __future__ import annotations

import numpy as np
import pandas as pd

from neuromorphic_event_backend.features.coupling_features import extract_coupling_features
from neuromorphic_event_backend.features.event_features import extract_event_features
from neuromorphic_event_backend.features.frequency_features import extract_frequency_features
from neuromorphic_event_backend.features.nonlinear_features import extract_nonlinear_features
from neuromorphic_event_backend.features.waveform_features import extract_waveform_features


def test_event_and_waveform_features_are_finite_where_expected() -> None:
    events = pd.DataFrame(
        {
            "timestamp_us": [0, 100, 200, 300],
            "x": [1, 2, 2, 3],
            "y": [1, 1, 2, 2],
            "polarity": [1, -1, 1, -1],
        }
    )
    event_values = extract_event_features(events, 0, 1000, (8, 8))
    assert event_values["event_count"] == 4
    assert event_values["positive_event_count"] == 2
    time = np.arange(200) / 1000
    signal = np.sin(2 * np.pi * 20 * time)
    waveform = extract_waveform_features(signal, 1000)
    frequency = extract_frequency_features(
        signal, 1000, {"low": [0, 10], "mid": [10, 100], "high": [100, 500]}
    )
    nonlinear = extract_nonlinear_features(signal, min_samples=32)
    coupling = extract_coupling_features(signal, np.roll(signal, 2), 1000)
    assert waveform["peak_to_peak"] > 1.9
    assert abs(frequency["dominant_frequency"] - 20) < 1
    assert np.isfinite(nonlinear["permutation_entropy"])
    assert coupling["phase_locking_value"] > 0.9


def test_short_signal_returns_nan_nonlinear_estimates() -> None:
    values = extract_nonlinear_features(np.arange(5), min_samples=16)
    assert all(np.isnan(value) for value in values.values())
