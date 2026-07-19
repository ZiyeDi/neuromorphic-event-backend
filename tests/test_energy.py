from __future__ import annotations

import numpy as np

from neuromorphic_event_backend.evaluation.energy import (
    energy_from_average_power,
    energy_per_event,
    integrate_measured_energy,
)


def test_trapezoid_energy_and_units() -> None:
    timestamp_us = np.array([0, 1_000_000])
    voltage = np.array([2.0, 2.0])
    current = np.array([0.5, 0.5])
    assert integrate_measured_energy(timestamp_us, voltage, current, "J") == 1.0
    assert integrate_measured_energy(timestamp_us, voltage, current, "mJ") == 1000.0
    assert energy_from_average_power(2.0, 0.5) == 1.0


def test_energy_per_event_handles_unavailable_and_zero() -> None:
    assert np.isnan(energy_per_event(np.nan, 10))
    assert np.isnan(energy_per_event(1.0, 0))
    assert energy_per_event(1.0, 4) == 0.25
