"""Online window inference and compact result generation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neuromorphic_event_backend.evaluation.compression import compression_metrics
from neuromorphic_event_backend.features.event_features import extract_event_features
from neuromorphic_event_backend.models.classical import model_score
from neuromorphic_event_backend.models.serialization import load_model_bundle


class OnlineDetector:
    """Run a frozen model bundle or an explicitly labeled demo heuristic."""

    def __init__(
        self,
        model_path: str | Path | None,
        threshold: float,
        resolution: tuple[int, int],
        payload_assumptions: dict[str, Any],
    ) -> None:
        self.bundle: dict[str, Any] | None = None
        if model_path is not None and Path(model_path).exists():
            self.bundle = load_model_bundle(model_path)
            threshold = float(self.bundle.get("threshold", threshold))
        self.threshold = threshold
        self.resolution = resolution
        self.payload_assumptions = payload_assumptions
        self.request_count = 0
        self.latencies_ms: list[float] = []

    def infer(self, events: list[dict[str, Any]], data_source: str = "measured") -> dict[str, Any]:
        """Infer one event window and return provenance-aware structured output."""
        start = time.perf_counter()
        frame = pd.DataFrame(events)
        if frame.empty:
            end_us = 0
            start_us = 0
            frame = pd.DataFrame(columns=["timestamp_us", "x", "y", "polarity"])
        else:
            required = {"timestamp_us", "x", "y", "polarity"}
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(f"Event window missing fields: {sorted(missing)}")
            start_us = float(frame["timestamp_us"].min())
            end_us = float(frame["timestamp_us"].max()) + 1
        features = extract_event_features(
            frame, start_us, max(end_us, start_us + 1), self.resolution
        )
        if self.bundle is not None:
            columns = self.bundle["feature_columns"]
            row = pd.DataFrame(
                [
                    {
                        column: features.get(column.removeprefix("event_"), np.nan)
                        for column in columns
                    }
                ]
            )
            values = self.bundle["imputer"].transform(row[columns])
            score = float(model_score(self.bundle["model"], values)[0])
            method = "trained_model"
        else:
            score = float(1 - np.exp(-len(frame) / 500))
            method = "synthetic_demo_heuristic_not_validated"
        anomalous = score >= self.threshold
        duration_s = max((end_us - start_us) / 1_000_000, 1e-6)
        compression = compression_metrics(
            len(frame), len(features), duration_s, self.payload_assumptions
        )
        latency_ms = (time.perf_counter() - start) * 1000
        self.request_count += 1
        self.latencies_ms.append(latency_ms)
        return {
            "timestamp_us": int(end_us),
            "anomaly_detected": bool(anomalous),
            "anomaly_score": score,
            "anomaly_type": "unknown" if anomalous else "normal",
            "confidence": float(
                abs(score - self.threshold) / max(self.threshold, 1 - self.threshold, 1e-12)
            ),
            "dynamical_regime": "unknown",
            "sensor_to_decision_latency_ms": latency_ms,
            "input_event_count": len(frame),
            "compressed_payload_bytes": int(compression["transmitted_payload_bytes"]),
            "raw_payload_bytes": int(compression["raw_payload_bytes"]),
            "compression_ratio": compression["compression_ratio"],
            "hardware_energy_per_event_nj": None,
            "data_source": data_source,
            "inference_method": method,
        }
