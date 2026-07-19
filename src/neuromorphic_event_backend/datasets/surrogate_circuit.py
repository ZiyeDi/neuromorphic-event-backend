"""Nonlinear surrogate used only for software integration tests and demos.

This is not a compact model of an NbO2 device or measured circuit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def simulate_surrogate_waveforms(
    events: pd.DataFrame,
    recordings: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Map event-rate drive through a configurable two-state nonlinear oscillator."""
    sample_rate = float(config.get("sample_rate_hz", 10_000))
    step_us = 1_000_000 / sample_rate
    alpha = float(config.get("alpha", 0.9))
    beta = float(config.get("beta", 0.7))
    gamma = float(config.get("gamma", 0.6))
    coupling = float(config.get("coupling", 0.45))
    input_gain = float(config.get("input_gain", 1.4))
    dt = float(config.get("dt_scale", 0.08))
    outputs: list[pd.DataFrame] = []
    for row in recordings.itertuples(index=False):
        subset = events.loc[events["recording_id"].eq(row.recording_id)].sort_values("timestamp_us")
        duration_us = int(row.duration_us)
        timestamps = np.arange(0, duration_us, step_us, dtype=np.float64)
        bin_edges = np.append(timestamps, duration_us + step_us)
        counts, _ = np.histogram(subset["timestamp_us"].to_numpy(), bins=bin_edges)
        scale = np.percentile(counts, 95) if np.any(counts) else 1.0
        drive = np.clip(counts / max(scale, 1.0), 0, 3)
        x = np.zeros(len(timestamps), dtype=np.float64)
        y = np.zeros(len(timestamps), dtype=np.float64)
        x[0], y[0] = -0.4, 0.2
        for index in range(1, len(timestamps)):
            dx = x[index - 1] - x[index - 1] ** 3 / 3 - y[index - 1] + input_gain * drive[index - 1]
            dy = gamma * (x[index - 1] + alpha - beta * y[index - 1]) + coupling * np.tanh(
                x[index - 1]
            )
            x[index] = np.clip(x[index - 1] + dt * dx, -4, 4)
            y[index] = np.clip(y[index - 1] + dt * dy, -4, 4)
        anomaly_start = row.anomaly_start_us
        abnormal = np.isfinite(anomaly_start) & (timestamps >= anomaly_start)
        outputs.append(
            pd.DataFrame(
                {
                    "timestamp_us": timestamps.round().astype(np.int64),
                    "vin_v": drive,
                    "out1_v": x,
                    "out2_v": y,
                    "sample_id": row.sample_id,
                    "run_id": row.run_id,
                    "recording_id": row.recording_id,
                    "label": abnormal.astype(np.int8),
                    "anomaly_type": np.where(abnormal, row.anomaly_type, "normal"),
                    "operating_voltage_v": np.nan,
                    "v_supply_v": np.nan,
                    "i_supply_a": np.nan,
                    "power_w": np.nan,
                    "data_source": "synthetic_surrogate",
                    "is_synthetic": True,
                    "surrogate_model": "two_state_nonlinear_oscillator_not_nb02",
                }
            )
        )
    return pd.concat(outputs, ignore_index=True)
