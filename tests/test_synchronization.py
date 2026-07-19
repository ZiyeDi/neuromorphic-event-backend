from __future__ import annotations

import pandas as pd
import pytest

from neuromorphic_event_backend.preprocessing.synchronization import synchronize_by_triggers


def test_trigger_alignment() -> None:
    events = pd.DataFrame({"timestamp_us": [100, 200]})
    waveforms = pd.DataFrame({"timestamp_us": [50, 150]})
    _, aligned, residual = synchronize_by_triggers(events, waveforms, 100, 50, 1)
    assert aligned["timestamp_us"].tolist() == [100, 200]
    assert residual == 0


def test_trigger_alignment_fails_loudly() -> None:
    events = pd.DataFrame({"timestamp_us": [100, 200]})
    waveforms = pd.DataFrame({"timestamp_us": [0, 100]})
    with pytest.raises(ValueError, match="Synchronization failed"):
        synchronize_by_triggers(events, waveforms, 50, 0, 10)
