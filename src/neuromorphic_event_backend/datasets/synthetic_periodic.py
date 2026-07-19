"""Periodic visual micro-anomaly generator for software validation only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from neuromorphic_event_backend.datasets.event_simulator import frames_to_events
from neuromorphic_event_backend.datasets.synthetic_anomalies import (
    ANOMALY_TYPES,
    anomaly_active,
    phase_for_anomaly,
)


def _render_frames(
    config: dict[str, Any], anomaly_type: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    width, height = map(int, config["resolution"])
    duration_ms = float(config["duration_ms"])
    frame_interval_ms = float(config["frame_interval_ms"])
    timestamps_us = np.arange(0, duration_ms * 1000, frame_interval_ms * 1000, dtype=np.int64)
    yy, xx = np.mgrid[0:height, 0:width]
    frames = np.empty((len(timestamps_us), height, width), dtype=np.float32)
    start_fraction = float(config.get("anomaly_start_fraction", 0.5))
    period_ms = float(config["motion_period_ms"])
    amplitude = float(config["motion_amplitude"])
    noise = float(config.get("noise_level", 0.0))
    center_y = height / 2
    for index, timestamp_us in enumerate(timestamps_us):
        time_ms = timestamp_us / 1000
        fraction = time_ms / duration_ms
        base_phase = 2 * np.pi * time_ms / period_ms
        phase = phase_for_anomaly(base_phase, fraction, anomaly_type, start_fraction)
        active = anomaly_active(fraction, anomaly_type, start_fraction)
        center_x = width / 2 + amplitude * np.sin(phase)
        if active and anomaly_type == "spatial_shift":
            center_x += width * 0.18
            center_y_now = center_y - height * 0.15
        else:
            center_y_now = center_y + 0.15 * amplitude * np.cos(phase)
        visible = not (
            active
            and anomaly_type in {"occlusion", "missing_cycle"}
            and 0.55 < fraction < (0.72 if anomaly_type == "occlusion" else 0.63)
        )
        intensity = 0.72
        if active and anomaly_type == "amplitude_perturbation":
            intensity *= 1.08
        spot = intensity * np.exp(-((xx - center_x) ** 2 + (yy - center_y_now) ** 2) / (2 * 2.5**2))
        stripe = 0.05 * (1 + np.sin(2 * np.pi * (xx / width) + phase))
        frame = 0.08 + stripe + (spot if visible else 0)
        frame += rng.normal(0, noise, size=frame.shape)
        frames[index] = np.clip(frame, 1e-4, 1.0)
    return frames, timestamps_us


def generate_periodic_dataset(
    config: dict[str, Any], random_seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate normal and ten anomaly classes with group-level provenance."""
    data_config = config["data"] if "data" in config else config
    classes = ["normal", *ANOMALY_TYPES]
    recording_count = int(data_config.get("recordings_per_class", 3))
    width, height = map(int, data_config["resolution"])
    start_fraction = float(data_config.get("anomaly_start_fraction", 0.5))
    duration_us = int(float(data_config["duration_ms"]) * 1000)
    all_events: list[pd.DataFrame] = []
    recording_rows: list[dict[str, Any]] = []
    sample_id = 0
    for class_index, anomaly_type in enumerate(classes):
        for replicate in range(recording_count):
            seed = random_seed + class_index * 1000 + replicate
            rng = np.random.default_rng(seed)
            frames, frame_times = _render_frames(data_config, anomaly_type, rng)
            events = frames_to_events(
                frames,
                frame_times,
                float(data_config["contrast_threshold"]),
                rng,
                float(data_config.get("timestamp_jitter_us", 0)),
                float(data_config.get("background_activity_rate", 0)),
            )
            recording_id = f"{anomaly_type}_{replicate:02d}"
            active = events["timestamp_us"] >= int(start_fraction * duration_us)
            events["sample_id"] = sample_id
            events["run_id"] = f"synthetic_run_{class_index:02d}_{replicate:02d}"
            events["recording_id"] = recording_id
            events["label"] = (active & (anomaly_type != "normal")).astype(np.int8)
            events["anomaly_type"] = np.where(events["label"].eq(1), anomaly_type, "normal")
            events["data_source"] = "synthetic"
            events["is_synthetic"] = True
            if anomaly_type == "event_dropout" and active.any():
                keep = np.ones(len(events), dtype=bool)
                positions = np.flatnonzero(active.to_numpy())
                probability = max(float(data_config.get("event_dropout_probability", 0.01)), 0.45)
                keep[positions] = rng.random(len(positions)) >= probability
                events = events.loc[keep].copy()
            elif anomaly_type == "polarity_imbalance" and active.any():
                drop = active & events["polarity"].eq(-1) & (rng.random(len(events)) < 0.8)
                events = events.loc[~drop].copy()
            elif anomaly_type == "event_burst":
                burst_n = max(200, len(events) // 8)
                burst = pd.DataFrame(
                    {
                        "timestamp_us": rng.integers(
                            int(start_fraction * duration_us),
                            int((start_fraction + 0.08) * duration_us),
                            burst_n,
                        ),
                        "x": rng.integers(0, width, burst_n),
                        "y": rng.integers(0, height, burst_n),
                        "polarity": rng.choice([-1, 1], burst_n),
                        "sample_id": sample_id,
                        "run_id": f"synthetic_run_{class_index:02d}_{replicate:02d}",
                        "recording_id": recording_id,
                        "label": 1,
                        "anomaly_type": anomaly_type,
                        "data_source": "synthetic",
                        "is_synthetic": True,
                    }
                )
                events = pd.concat([events, burst], ignore_index=True)
            events = events.sort_values("timestamp_us", kind="stable").reset_index(drop=True)
            all_events.append(events)
            recording_rows.append(
                {
                    "sample_id": sample_id,
                    "run_id": f"synthetic_run_{class_index:02d}_{replicate:02d}",
                    "recording_id": recording_id,
                    "anomaly_type": anomaly_type,
                    "duration_us": duration_us,
                    "anomaly_start_us": int(start_fraction * duration_us)
                    if anomaly_type != "normal"
                    else np.nan,
                    "random_seed": seed,
                    "data_source": "synthetic",
                    "is_synthetic": True,
                }
            )
            sample_id += 1
    return pd.concat(all_events, ignore_index=True), pd.DataFrame(recording_rows)
