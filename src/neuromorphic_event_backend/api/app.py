"""FastAPI application factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException

from neuromorphic_event_backend.api.agent_adapter import to_agent_message
from neuromorphic_event_backend.api.models import (
    FileInferenceRequest,
    InferenceResponse,
    WindowInferenceRequest,
)
from neuromorphic_event_backend.evaluation.latency import latency_summary
from neuromorphic_event_backend.io.event_loader import load_events
from neuromorphic_event_backend.online.online_detector import OnlineDetector


def create_app(config: dict[str, Any] | None = None) -> FastAPI:
    """Create an API that remains healthy when an optional checkpoint is absent."""
    options = config or {}
    payload_path = Path(options.get("payload_config", "configs/payload_assumptions.yaml"))
    if payload_path.exists():
        with payload_path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
    else:
        payload = {
            "event_bytes": 8,
            "feature_dtype_bytes": 4,
            "packet_header_bytes": 12,
            "anomaly_packet_fields": 7,
        }
    detector = OnlineDetector(
        options.get("model_path"),
        float(options.get("threshold", 0.5)),
        tuple(options.get("resolution", [48, 48])),
        payload,
    )
    app = FastAPI(title="Neuromorphic Event Backend", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_loaded": detector.bundle is not None}

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        return {
            "model_loaded": detector.bundle is not None,
            "threshold": detector.threshold,
            "fallback": None if detector.bundle else "synthetic_demo_heuristic_not_validated",
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return {"request_count": detector.request_count, **latency_summary(detector.latencies_ms)}

    @app.post("/infer/window", response_model=InferenceResponse)
    def infer_window(request: WindowInferenceRequest) -> dict[str, Any]:
        return detector.infer([event.model_dump() for event in request.events], request.data_source)

    @app.post("/infer/file")
    def infer_file(request: FileInferenceRequest) -> dict[str, Any]:
        try:
            events = load_events(request.path)
        except (FileNotFoundError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        records = events[["timestamp_us", "x", "y", "polarity"]].to_dict("records")
        result = detector.infer(records, request.data_source)
        return {"result": result, "agent_message": to_agent_message(result)}

    return app


app = create_app()
