from __future__ import annotations

from neuromorphic_event_backend.evaluation.compression import (
    compression_metrics,
    raw_event_transport_metrics,
)


def test_compression_uses_explicit_assumptions() -> None:
    assumptions = {
        "event_bytes": 8,
        "feature_dtype_bytes": 4,
        "packet_header_bytes": 12,
        "anomaly_packet_fields": 7,
    }
    result = compression_metrics(100, 10, 0.05, assumptions)
    assert result["raw_payload_bytes"] == 800
    assert result["transmitted_payload_bytes"] == 52
    assert result["compression_ratio"] == 800 / 52
    assert 0 < result["bandwidth_reduction"] < 1


def test_anomaly_only_sends_nothing_for_normal_window() -> None:
    assumptions = {
        "event_bytes": 8,
        "feature_dtype_bytes": 4,
        "packet_header_bytes": 12,
        "anomaly_packet_fields": 7,
    }
    result = compression_metrics(100, 10, 0.05, assumptions, anomalous=False, anomaly_only=True)
    assert result["transmitted_payload_bytes"] == 0


def test_raw_event_transport_has_no_compression() -> None:
    assumptions = {
        "event_bytes": 8,
        "feature_dtype_bytes": 4,
        "packet_header_bytes": 12,
        "anomaly_packet_fields": 7,
    }
    result = raw_event_transport_metrics(100, 0.05, assumptions)
    assert result["raw_payload_bytes"] == 800
    assert result["transmitted_payload_bytes"] == 800
    assert result["compression_ratio"] == 1
    assert result["bandwidth_reduction_percent"] == 0
