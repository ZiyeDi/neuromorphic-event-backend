"""Compact Agent perception message adapter."""

from __future__ import annotations

from typing import Any


def to_agent_message(result: dict[str, Any], location: list[int] | None = None) -> dict[str, Any]:
    """Convert a full detector result to a compact perception message."""
    score = float(result["anomaly_score"])
    urgency = "high" if score >= 0.9 else "medium" if score >= 0.6 else "low"
    return {
        "type": "visual_anomaly",
        "time": int(result["timestamp_us"]),
        "state": result["anomaly_type"],
        "score": score,
        "location": location,
        "urgency": urgency,
    }
