"""Timestamp-bounded event ring buffer."""

from __future__ import annotations

from collections import deque
from typing import Any


class EventRingBuffer:
    """Keep only events within a rolling microsecond horizon."""

    def __init__(self, horizon_us: int) -> None:
        if horizon_us <= 0:
            raise ValueError("horizon_us must be positive")
        self.horizon_us = horizon_us
        self._events: deque[dict[str, Any]] = deque()

    def append(self, event: dict[str, Any]) -> None:
        """Append one time-ordered event and evict expired history."""
        timestamp = int(event["timestamp_us"])
        if self._events and timestamp < int(self._events[-1]["timestamp_us"]):
            raise ValueError("Streaming events must be time ordered")
        self._events.append(dict(event))
        cutoff = timestamp - self.horizon_us
        while self._events and int(self._events[0]["timestamp_us"]) < cutoff:
            self._events.popleft()

    def extend(self, events: list[dict[str, Any]]) -> None:
        """Append a batch."""
        for event in events:
            self.append(event)

    def snapshot(self) -> list[dict[str, Any]]:
        """Return a defensive copy of the current window."""
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)
