"""Configurable oscilloscope CSV adapter."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TIME_TO_US = {"s": 1_000_000.0, "ms": 1_000.0, "us": 1.0, "µs": 1.0}


def _read_csv(path: Path, config: dict[str, Any]) -> pd.DataFrame:
    delimiter = config.get("delimiter", "auto")
    sep = None if delimiter == "auto" else delimiter
    return pd.read_csv(
        path,
        sep=sep,
        engine="python" if sep is None else "c",
        skiprows=int(config.get("skip_rows", 0)),
    )


def adapt_oscilloscope_files(paths: list[str | Path], config: dict[str, Any]) -> pd.DataFrame:
    """Map vendor CSV columns, convert time, detect triggers, and merge files."""
    columns = config["columns"]
    factor = TIME_TO_US.get(str(config.get("time_unit", "s")).lower())
    if factor is None:
        raise ValueError(f"Unsupported time unit: {config.get('time_unit')}")
    threshold = float(config.get("trigger_threshold", 0.5))
    refractory = float(config.get("trigger_refractory_period_us", 0))
    sync_offset = float(config.get("sync_offset_us", 0))
    outputs: list[pd.DataFrame] = []
    sample_id = 0
    for path_like in paths:
        path = Path(path_like)
        raw = _read_csv(path, config)
        required = [columns["time"], columns["input"], columns["out1"], columns["out2"]]
        missing = sorted(set(required) - set(raw.columns))
        if missing:
            raise ValueError(f"{path.name} missing configured columns: {missing}")
        time_us = pd.to_numeric(raw[columns["time"]], errors="coerce").to_numpy() * factor
        vin = pd.to_numeric(raw[columns["input"]], errors="coerce").to_numpy()
        rising = np.flatnonzero((vin[1:] >= threshold) & (vin[:-1] < threshold)) + 1
        accepted: list[int] = []
        for index in rising:
            if not accepted or time_us[index] - time_us[accepted[-1]] >= refractory:
                accepted.append(int(index))
        boundaries = accepted or [0]
        boundaries = [*boundaries, len(raw)]
        for left, right in pairwise(boundaries):
            if right - left < 2:
                continue
            segment = pd.DataFrame(
                {
                    "timestamp_us": time_us[left:right] - time_us[left] + sync_offset,
                    "vin_v": vin[left:right],
                    "out1_v": pd.to_numeric(raw[columns["out1"]], errors="coerce").to_numpy()[
                        left:right
                    ],
                    "out2_v": pd.to_numeric(raw[columns["out2"]], errors="coerce").to_numpy()[
                        left:right
                    ],
                    "sample_id": sample_id,
                    "run_id": path.stem,
                    "recording_id": f"{path.stem}_trigger_{sample_id}",
                    "label": 0,
                    "anomaly_type": "unknown",
                    "operating_voltage_v": config.get("operating_voltage_v", np.nan),
                    "v_supply_v": np.nan,
                    "i_supply_a": np.nan,
                    "power_w": np.nan,
                    "source_file": str(path.resolve()),
                }
            )
            if "supply_current" in columns and columns["supply_current"] in raw:
                segment["i_supply_a"] = pd.to_numeric(
                    raw[columns["supply_current"]], errors="coerce"
                ).to_numpy()[left:right]
            if "supply_voltage" in columns and columns["supply_voltage"] in raw:
                segment["v_supply_v"] = pd.to_numeric(
                    raw[columns["supply_voltage"]], errors="coerce"
                ).to_numpy()[left:right]
            outputs.append(segment)
            sample_id += 1
    if not outputs:
        raise ValueError("No valid oscilloscope segments were produced")
    return pd.concat(outputs, ignore_index=True)
