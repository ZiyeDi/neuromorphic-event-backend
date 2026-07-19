"""Sliding-window streaming orchestration."""

from __future__ import annotations

from typing import Any

from neuromorphic_event_backend.online.online_detector import OnlineDetector
from neuromorphic_event_backend.online.ring_buffer import EventRingBuffer


class StreamProcessor:
    """Update a ring buffer and emit decisions at a configured stride."""

    def __init__(self, detector: OnlineDetector, window_us: int, stride_us: int) -> None:
        self.detector = detector
        self.buffer = EventRingBuffer(window_us)
        self.stride_us = stride_us
        self.last_decision_us: int | None = None

    def push(self, event: dict[str, Any]) -> dict[str, Any] | None:
        """Push one event and optionally emit a decision."""
        self.buffer.append(event)
        timestamp = int(event["timestamp_us"])
        if self.last_decision_us is None or timestamp - self.last_decision_us >= self.stride_us:
            self.last_decision_us = timestamp
            return self.detector.infer(self.buffer.snapshot())
        return None
