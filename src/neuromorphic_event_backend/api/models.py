"""Pydantic request and response contracts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EventInput(BaseModel):
    """Minimal event accepted by the online API."""

    timestamp_us: int = Field(ge=0)
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    polarity: int


class WindowInferenceRequest(BaseModel):
    """One event window inference request."""

    events: list[EventInput]
    data_source: str = "measured"


class FileInferenceRequest(BaseModel):
    """Server-local event file request."""

    path: str
    data_source: str = "measured"


class InferenceResponse(BaseModel):
    """Structured sensor decision for an Agent or application."""

    timestamp_us: int
    anomaly_detected: bool
    anomaly_score: float
    anomaly_type: str
    confidence: float
    dynamical_regime: str
    sensor_to_decision_latency_ms: float
    input_event_count: int
    compressed_payload_bytes: int
    raw_payload_bytes: int
    compression_ratio: float
    hardware_energy_per_event_nj: float | None
    data_source: str
    inference_method: str
