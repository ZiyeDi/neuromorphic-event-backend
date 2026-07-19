"""Definitions for the periodic visual anomaly benchmark."""

from __future__ import annotations

ANOMALY_TYPES = [
    "phase_slip",
    "missing_cycle",
    "speed_drift",
    "abrupt_speed_change",
    "spatial_shift",
    "occlusion",
    "event_burst",
    "event_dropout",
    "polarity_imbalance",
    "amplitude_perturbation",
]


def anomaly_active(time_fraction: float, anomaly_type: str, start_fraction: float) -> bool:
    """Return whether a synthetic anomaly is active at a normalized time."""
    return anomaly_type != "normal" and time_fraction >= start_fraction


def phase_for_anomaly(
    base_phase: float,
    time_fraction: float,
    anomaly_type: str,
    start_fraction: float,
) -> float:
    """Apply timing anomalies without using labels downstream."""
    if time_fraction < start_fraction:
        return base_phase
    elapsed = max(time_fraction - start_fraction, 0.0)
    if anomaly_type == "phase_slip":
        return base_phase + 1.1
    if anomaly_type == "speed_drift":
        return base_phase * (1.0 + 0.6 * elapsed)
    if anomaly_type == "abrupt_speed_change":
        return base_phase + base_phase * 0.55 * elapsed
    return base_phase
