"""Measured energy calculations with explicit units and N/A handling."""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid

ENERGY_FACTORS = {"J": 1.0, "mJ": 1e3, "uJ": 1e6, "µJ": 1e6, "nJ": 1e9, "pJ": 1e12}


def convert_energy(value_j: float, unit: str) -> float:
    """Convert joules to a supported display unit."""
    if unit not in ENERGY_FACTORS:
        raise ValueError(f"Unsupported energy unit: {unit}")
    return float(value_j * ENERGY_FACTORS[unit])


def integrate_measured_energy(
    timestamp_us: np.ndarray,
    supply_voltage_v: np.ndarray,
    supply_current_a: np.ndarray,
    unit: str = "J",
) -> float:
    """Integrate measured V(t)I(t) using the trapezoid rule."""
    time = np.asarray(timestamp_us, dtype=float) * 1e-6
    voltage = np.asarray(supply_voltage_v, dtype=float)
    current = np.asarray(supply_current_a, dtype=float)
    if len(time) < 2 or np.isnan(voltage).all() or np.isnan(current).all():
        return np.nan
    valid = np.isfinite(time) & np.isfinite(voltage) & np.isfinite(current)
    if valid.sum() < 2:
        return np.nan
    joules = float(trapezoid(voltage[valid] * current[valid], time[valid]))
    return convert_energy(joules, unit)


def energy_from_average_power(power_w: float | None, duration_s: float, unit: str = "J") -> float:
    """Compute measured average-power energy or return NaN when unavailable."""
    if power_w is None or not np.isfinite(power_w):
        return np.nan
    return convert_energy(float(power_w) * duration_s, unit)


def energy_per_event(window_energy: float, event_count: int) -> float:
    """Compute energy/event without division by zero or invented values."""
    if event_count <= 0 or not np.isfinite(window_energy):
        return np.nan
    return float(window_energy / event_count)
