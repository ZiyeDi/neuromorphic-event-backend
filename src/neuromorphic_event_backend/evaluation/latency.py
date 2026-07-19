"""Latency distribution summaries."""

from __future__ import annotations

import numpy as np


def latency_summary(values_ms: list[float] | np.ndarray) -> dict[str, float]:
    """Return p50/p95/p99 and throughput from measured latencies."""
    values = np.asarray(values_ms, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {
            key: np.nan
            for key in [
                "latency_p50",
                "latency_p95",
                "latency_p99",
                "throughput_windows_per_second",
            ]
        }
    return {
        "latency_p50": float(np.percentile(values, 50)),
        "latency_p95": float(np.percentile(values, 95)),
        "latency_p99": float(np.percentile(values, 99)),
        "throughput_windows_per_second": float(1000 / max(np.mean(values), 1e-12)),
    }
