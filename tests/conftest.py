"""Shared deterministic test fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture
def small_config() -> dict:
    """Return a fast configuration that still contains every anomaly class."""
    return {
        "random_seed": 7,
        "data": {
            "resolution": [24, 24],
            "duration_ms": 300,
            "frame_interval_ms": 10,
            "recordings_per_class": 1,
            "contrast_threshold": 0.2,
            "background_activity_rate": 0.0002,
            "timestamp_jitter_us": 5,
            "event_dropout_probability": 0.05,
            "motion_period_ms": 100,
            "motion_amplitude": 6,
            "noise_level": 0.005,
            "anomaly_start_fraction": 0.5,
        },
        "windowing": {"window_size_ms": 50, "window_stride_ms": 50},
        "surrogate": {
            "sample_rate_hz": 2000,
            "alpha": 0.9,
            "beta": 0.7,
            "gamma": 0.6,
            "coupling": 0.45,
            "input_gain": 1.4,
            "dt_scale": 0.08,
        },
        "split": {"train_fraction": 0.6, "validation_fraction": 0.2, "test_fraction": 0.2},
        "features": {
            "nonlinear_enabled": True,
            "recurrence_enabled": True,
            "min_nonlinear_samples": 16,
            "frequency_bands_hz": {"low": [0, 20], "mid": [20, 200], "high": [200, 1000]},
        },
    }
