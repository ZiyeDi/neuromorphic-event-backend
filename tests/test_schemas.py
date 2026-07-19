from __future__ import annotations

import pandas as pd
import pytest

from neuromorphic_event_backend.schemas import validate_events


def test_event_schema_normalizes_polarity() -> None:
    events = pd.DataFrame(
        {
            "timestamp_us": [2, 1],
            "x": [1, 2],
            "y": [1, 2],
            "polarity": [0, 1],
            "sample_id": [0, 0],
            "run_id": ["r", "r"],
            "recording_id": ["rec", "rec"],
            "label": [0, 1],
            "anomaly_type": ["normal", "burst"],
        }
    )
    result = validate_events(events, (4, 4))
    assert result["timestamp_us"].tolist() == [1, 2]
    assert set(result["polarity"]) == {-1, 1}


def test_event_schema_rejects_invalid_coordinates() -> None:
    events = pd.DataFrame(
        {
            "timestamp_us": [0],
            "x": [5],
            "y": [0],
            "polarity": [1],
            "sample_id": [0],
            "run_id": ["r"],
            "recording_id": ["rec"],
            "label": [0],
            "anomaly_type": ["normal"],
        }
    )
    with pytest.raises(ValueError, match="outside"):
        validate_events(events, (4, 4))
