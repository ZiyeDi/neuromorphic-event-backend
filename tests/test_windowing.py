from __future__ import annotations

import pandas as pd

from neuromorphic_event_backend.datasets.windowing import (
    fixed_event_count_windows,
    fixed_time_windows,
)


def test_fixed_time_windows_do_not_cross_recordings() -> None:
    recordings = pd.DataFrame(
        [
            {
                "sample_id": 0,
                "run_id": "r0",
                "recording_id": "a",
                "duration_us": 100_000,
                "anomaly_start_us": 60_000,
                "anomaly_type": "phase_slip",
                "data_source": "synthetic",
                "is_synthetic": True,
            },
            {
                "sample_id": 1,
                "run_id": "r1",
                "recording_id": "b",
                "duration_us": 100_000,
                "anomaly_start_us": float("nan"),
                "anomaly_type": "normal",
                "data_source": "synthetic",
                "is_synthetic": True,
            },
        ]
    )
    windows = fixed_time_windows(recordings, 50, 25)
    assert windows.groupby("window_id")["recording_id"].nunique().max() == 1
    assert windows.loc[windows["recording_id"].eq("b"), "label"].sum() == 0


def test_fixed_event_count_windows() -> None:
    events = pd.DataFrame(
        {
            "timestamp_us": range(10),
            "recording_id": ["a"] * 10,
            "run_id": ["r"] * 10,
            "label": [0] * 5 + [1] * 5,
            "anomaly_type": ["normal"] * 5 + ["burst"] * 5,
        }
    )
    windows = fixed_event_count_windows(events, 4)
    assert windows["event_count"].tolist() == [4, 4, 2]
