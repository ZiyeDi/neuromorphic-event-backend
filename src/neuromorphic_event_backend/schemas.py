"""Canonical tabular schemas and validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

EVENT_COLUMNS = [
    "timestamp_us",
    "x",
    "y",
    "polarity",
    "sample_id",
    "run_id",
    "recording_id",
    "label",
    "anomaly_type",
]

WAVEFORM_COLUMNS = [
    "timestamp_us",
    "vin_v",
    "out1_v",
    "out2_v",
    "sample_id",
    "run_id",
    "recording_id",
    "label",
    "anomaly_type",
    "operating_voltage_v",
    "v_supply_v",
    "i_supply_a",
    "power_w",
]


class ExperimentMetadata(BaseModel):
    """Minimum provenance contract for measured or synthetic recordings."""

    model_config = ConfigDict(extra="allow")

    sample_rate_hz: float
    event_sensor_resolution: tuple[int, int]
    window_size_ms: float
    window_stride_ms: float
    operating_voltage_v: float | None = None
    input_pulse_width_us: float | None = None
    input_pulse_interval_us: float | None = None
    circuit_condition: str
    device_id: str
    measurement_date: str
    data_source: str
    is_synthetic: bool
    notes: str = ""
    random_seed: int | None = Field(default=None, ge=0)


def require_columns(frame: pd.DataFrame, columns: list[str], kind: str) -> None:
    """Raise a clear error when required columns are absent."""
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{kind} data missing required columns: {missing}")


def validate_events(frame: pd.DataFrame, resolution: tuple[int, int] | None = None) -> pd.DataFrame:
    """Validate and standardize a canonical event table."""
    require_columns(frame, EVENT_COLUMNS, "Event")
    events = frame.copy()
    for column in ["timestamp_us", "x", "y", "sample_id", "label"]:
        events[column] = pd.to_numeric(events[column], errors="raise").astype(np.int64)
    polarity = pd.to_numeric(events["polarity"], errors="raise").astype(np.int8)
    values = set(polarity.unique().tolist())
    if values.issubset({0, 1}):
        polarity = polarity.replace({0: -1, 1: 1})
    if not set(polarity.unique().tolist()).issubset({-1, 1}):
        raise ValueError("Polarity must be encoded as 0/1 or -1/+1")
    events["polarity"] = polarity
    if (events["timestamp_us"] < 0).any():
        raise ValueError("Event timestamps must be non-negative")
    if not set(events["label"].unique()).issubset({0, 1}):
        raise ValueError("Event labels must be binary")
    if resolution is not None:
        width, height = resolution
        invalid = (
            (events["x"] < 0) | (events["x"] >= width) | (events["y"] < 0) | (events["y"] >= height)
        )
        if invalid.any():
            raise ValueError(f"Found {int(invalid.sum())} coordinates outside {resolution}")
    return events.sort_values(["recording_id", "timestamp_us"], kind="stable").reset_index(
        drop=True
    )


def validate_waveforms(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate canonical Out1/Out2 waveform data without inventing power values."""
    required = [
        column
        for column in WAVEFORM_COLUMNS
        if column not in {"v_supply_v", "i_supply_a", "power_w"}
    ]
    require_columns(frame, required, "Waveform")
    waveforms = frame.copy()
    for optional in ["v_supply_v", "i_supply_a", "power_w"]:
        if optional not in waveforms:
            waveforms[optional] = np.nan
    numeric = [
        "timestamp_us",
        "vin_v",
        "out1_v",
        "out2_v",
        "operating_voltage_v",
        "v_supply_v",
        "i_supply_a",
        "power_w",
    ]
    for column in numeric:
        waveforms[column] = pd.to_numeric(waveforms[column], errors="coerce")
    if waveforms[["timestamp_us", "vin_v", "out1_v", "out2_v"]].isna().any().any():
        raise ValueError("Waveform time, vin_v, out1_v, and out2_v may not be missing")
    return waveforms.sort_values(["recording_id", "timestamp_us"], kind="stable").reset_index(
        drop=True
    )


def metadata_from_mapping(data: dict[str, Any]) -> ExperimentMetadata:
    """Validate metadata with Pydantic."""
    return ExperimentMetadata.model_validate(data)
