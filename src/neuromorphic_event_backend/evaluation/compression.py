"""Config-explicit transmission accounting."""

from __future__ import annotations

from typing import Any


def raw_event_transport_metrics(
    event_count: int,
    window_duration_s: float,
    assumptions: dict[str, Any],
) -> dict[str, float]:
    """Account for transmitting every raw event without feature compression."""
    raw = int(event_count * int(assumptions["event_bytes"]))
    return {
        "raw_payload_bytes": float(raw),
        "transmitted_payload_bytes": float(raw),
        "compression_ratio": 1.0,
        "bandwidth_reduction": 0.0,
        "bandwidth_reduction_percent": 0.0,
        "packets_per_second": float(1 / max(window_duration_s, 1e-12)),
        "events_per_packet": float(event_count),
        "bytes_per_second": float(raw / max(window_duration_s, 1e-12)),
    }


def compression_metrics(
    event_count: int,
    feature_count: int,
    window_duration_s: float,
    assumptions: dict[str, Any],
    anomalous: bool = False,
    anomaly_only: bool = False,
) -> dict[str, float]:
    """Compare raw event bytes with a feature or anomaly packet."""
    event_bytes = int(assumptions["event_bytes"])
    feature_bytes = int(assumptions["feature_dtype_bytes"])
    header_bytes = int(assumptions["packet_header_bytes"])
    raw = int(event_count * event_bytes)
    if anomaly_only:
        transmitted = (
            header_bytes + int(assumptions.get("anomaly_packet_fields", 7)) * feature_bytes
            if anomalous
            else 0
        )
    else:
        transmitted = header_bytes + feature_count * feature_bytes
    ratio = float(raw / transmitted) if transmitted > 0 else (float("inf") if raw > 0 else 1.0)
    reduction = float(1 - transmitted / raw) if raw > 0 else 0.0
    return {
        "raw_payload_bytes": float(raw),
        "transmitted_payload_bytes": float(transmitted),
        "compression_ratio": ratio,
        "bandwidth_reduction": reduction,
        "bandwidth_reduction_percent": reduction * 100,
        "packets_per_second": float((1 if transmitted > 0 else 0) / max(window_duration_s, 1e-12)),
        "events_per_packet": float(event_count) if transmitted > 0 else 0.0,
        "bytes_per_second": float(transmitted / max(window_duration_s, 1e-12)),
    }
