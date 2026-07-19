from __future__ import annotations

import numpy as np
import pandas as pd

from neuromorphic_event_backend.cli import extract_features, prepare
from neuromorphic_event_backend.config import save_yaml


def test_measured_prepare_and_extract_route(tmp_path) -> None:
    root = tmp_path / "project"
    configs = root / "configs"
    raw_scope = root / "data" / "raw" / "oscilloscope"
    raw_scope.mkdir(parents=True)
    configs.mkdir(parents=True)
    event_parts = []
    for index in range(3):
        stem = f"capture{index}"
        time = np.arange(20) * 0.001
        pd.DataFrame(
            {
                "Time": time,
                "CH1": [0, *([1] * 19)],
                "CH2": np.sin(np.arange(20) / 3 + index),
                "CH3": np.cos(np.arange(20) / 3 + index),
            }
        ).to_csv(raw_scope / f"{stem}.csv", index=False)
        recording_id = f"{stem}_trigger_{index}"
        event_parts.append(
            pd.DataFrame(
                {
                    "timestamp_us": np.arange(19) * 1000,
                    "x": np.arange(19) % 8,
                    "y": np.arange(19) % 6,
                    "polarity": np.where(np.arange(19) % 2, 1, -1),
                    "sample_id": index,
                    "run_id": f"run{index}",
                    "recording_id": recording_id,
                    "label": np.where(np.arange(19) >= 10, 1, 0),
                    "anomaly_type": np.where(np.arange(19) >= 10, "phase_slip", "normal"),
                }
            )
        )
    events = pd.concat(event_parts, ignore_index=True)
    event_path = root / "data" / "raw" / "events.parquet"
    event_path.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(event_path, index=False)
    measured_config = {
        "data_source": "measured",
        "event_path": "data/raw/events.parquet",
        "waveform_glob": "data/raw/oscilloscope/*.csv",
        "metadata_path": "data/raw/metadata.yaml",
        "processed_dir": "data/processed",
        "columns": {"time": "Time", "input": "CH1", "out1": "CH2", "out2": "CH3"},
        "time_unit": "s",
        "delimiter": "auto",
        "trigger_threshold": 0.5,
        "trigger_refractory_period_us": 1000,
        "sync_offset_us": 0,
        "alignment_tolerance_us": 1,
        "window_size_ms": 5,
        "window_stride_ms": 5,
        "random_seed": 3,
    }
    save_yaml(measured_config, configs / "measured_data.yaml")
    save_yaml(
        {
            "sample_rate_hz": 1000,
            "event_sensor_resolution": [8, 6],
            "window_size_ms": 5,
            "window_stride_ms": 5,
            "operating_voltage_v": 4.3,
            "input_pulse_width_us": 1000,
            "input_pulse_interval_us": 5000,
            "circuit_condition": "feedback_on",
            "device_id": "test_device",
            "measurement_date": "2026-07-19",
            "data_source": "measured",
            "is_synthetic": False,
        },
        root / "data" / "raw" / "metadata.yaml",
    )
    feature_config = {
        "nonlinear_enabled": False,
        "recurrence_enabled": False,
        "min_nonlinear_samples": 16,
        "frequency_bands_hz": {"low": [0, 20], "mid": [20, 200], "high": [200, 500]},
    }
    save_yaml(feature_config, configs / "feature_extraction.yaml")
    prepare(configs / "measured_data.yaml")
    extract_features(configs / "feature_extraction.yaml")
    for representation in [
        "raw_event",
        "software_event_features",
        "circuit_features",
        "circuit_event_fusion",
    ]:
        assert (root / "data" / "processed" / f"features_{representation}.parquet").exists()
