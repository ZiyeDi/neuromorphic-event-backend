from __future__ import annotations

import pytest

from neuromorphic_event_backend.online.ring_buffer import EventRingBuffer


def test_ring_buffer_evicts_old_events() -> None:
    buffer = EventRingBuffer(100)
    buffer.extend([{"timestamp_us": 0}, {"timestamp_us": 50}, {"timestamp_us": 150}])
    assert [event["timestamp_us"] for event in buffer.snapshot()] == [50, 150]
    with pytest.raises(ValueError, match="time ordered"):
        buffer.append({"timestamp_us": 100})
