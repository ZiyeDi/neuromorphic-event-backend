"""Leakage-safe feature table construction for four representations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from neuromorphic_event_backend.datasets.windowing import slice_window
from neuromorphic_event_backend.features.coupling_features import extract_coupling_features
from neuromorphic_event_backend.features.event_features import (
    extract_event_features,
    raw_event_embedding,
)
from neuromorphic_event_backend.features.frequency_features import extract_frequency_features
from neuromorphic_event_backend.features.nonlinear_features import extract_nonlinear_features
from neuromorphic_event_backend.features.waveform_features import extract_waveform_features

META_COLUMNS = [
    "window_id",
    "sample_id",
    "run_id",
    "recording_id",
    "start_us",
    "end_us",
    "label",
    "anomaly_type",
    "split",
    "data_source",
    "is_synthetic",
]


def _prefix(values: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}{key}": value for key, value in values.items()}


def build_feature_tables(
    events: pd.DataFrame,
    waveforms: pd.DataFrame,
    windows: pd.DataFrame,
    resolution: tuple[int, int],
    sample_rate_hz: float,
    config: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    """Build raw, software, circuit, and fusion tables from identical windows."""
    raw_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    circuit_rows: list[dict[str, Any]] = []
    bands = config.get(
        "frequency_bands_hz",
        {"low": [0, 50], "mid": [50, 500], "high": [500, sample_rate_hz / 2]},
    )
    for window in windows.itertuples(index=False):
        metadata = {name: getattr(window, name) for name in META_COLUMNS if hasattr(window, name)}
        event_window = slice_window(events, window)
        waveform_window = slice_window(waveforms, window)
        raw_rows.append(
            {
                **metadata,
                **raw_event_embedding(event_window, window.start_us, window.end_us, resolution),
            }
        )
        event_rows.append(
            {
                **metadata,
                **_prefix(
                    extract_event_features(
                        event_window, window.start_us, window.end_us, resolution
                    ),
                    "event_",
                ),
            }
        )
        circuit: dict[str, float] = {}
        if len(waveform_window) >= 3:
            for channel in ["out1_v", "out2_v"]:
                signal_values = waveform_window[channel].to_numpy(dtype=float)
                prefix = "out1_" if channel == "out1_v" else "out2_"
                circuit.update(
                    _prefix(extract_waveform_features(signal_values, sample_rate_hz), prefix)
                )
                circuit.update(
                    _prefix(
                        extract_frequency_features(signal_values, sample_rate_hz, bands), prefix
                    )
                )
                if config.get("nonlinear_enabled", True):
                    circuit.update(
                        _prefix(
                            extract_nonlinear_features(
                                signal_values,
                                int(config.get("min_nonlinear_samples", 64)),
                                bool(config.get("recurrence_enabled", True)),
                            ),
                            prefix,
                        )
                    )
            circuit.update(
                extract_coupling_features(
                    waveform_window["out1_v"].to_numpy(),
                    waveform_window["out2_v"].to_numpy(),
                    sample_rate_hz,
                )
            )
            circuit["operating_voltage_v"] = float(waveform_window["operating_voltage_v"].mean())
            circuit["input_pulse_rate"] = float(
                np.mean(waveform_window["vin_v"] > np.median(waveform_window["vin_v"]))
            )
            circuit["input_pulse_amplitude"] = float(np.ptp(waveform_window["vin_v"]))
        circuit_rows.append({**metadata, **circuit})
    raw = pd.DataFrame(raw_rows)
    event = pd.DataFrame(event_rows)
    circuit = pd.DataFrame(circuit_rows)
    metadata_columns = [column for column in META_COLUMNS if column in event.columns]
    circuit_features = [column for column in circuit.columns if column not in metadata_columns]
    fusion = event.merge(
        circuit[["window_id", *circuit_features]], on="window_id", how="left", validate="one_to_one"
    )
    return {
        "raw_event": raw,
        "software_event_features": event,
        "circuit_features": circuit,
        "circuit_event_fusion": fusion,
    }


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return numeric model inputs, explicitly excluding labels and provenance."""
    excluded = set(META_COLUMNS) | {"previous_window_state", "history_state"}
    return [
        column
        for column in frame.select_dtypes(include=[np.number]).columns
        if column not in excluded
    ]
