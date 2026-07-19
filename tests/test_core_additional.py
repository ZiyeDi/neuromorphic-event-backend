from __future__ import annotations

import json

import numpy as np
import pandas as pd

from neuromorphic_event_backend.api.agent_adapter import to_agent_message
from neuromorphic_event_backend.config import config_digest, load_config, save_yaml, set_random_seed
from neuromorphic_event_backend.evaluation.anomaly_metrics import (
    anomaly_metrics,
    detection_delays_ms,
)
from neuromorphic_event_backend.evaluation.bootstrap import bootstrap_confidence_interval
from neuromorphic_event_backend.evaluation.classification_metrics import regime_metrics
from neuromorphic_event_backend.evaluation.latency import latency_summary
from neuromorphic_event_backend.evaluation.statistical_tests import paired_wilcoxon
from neuromorphic_event_backend.io.event_loader import load_events, save_events
from neuromorphic_event_backend.io.metadata_loader import load_metadata
from neuromorphic_event_backend.io.oscilloscope_adapter import adapt_oscilloscope_files
from neuromorphic_event_backend.io.waveform_loader import load_waveforms, save_waveforms
from neuromorphic_event_backend.models.classical import (
    build_classical_model,
    model_score,
    parameter_count,
)
from neuromorphic_event_backend.models.regime import classify_regime_from_features
from neuromorphic_event_backend.models.serialization import load_model_bundle, save_model_bundle
from neuromorphic_event_backend.online.online_detector import OnlineDetector
from neuromorphic_event_backend.online.stream_processor import StreamProcessor
from neuromorphic_event_backend.preprocessing.event_preprocessing import (
    event_frame,
    preprocess_events,
    time_surface,
    voxel_grid,
)
from neuromorphic_event_backend.preprocessing.normalization import TrainingStandardizer
from neuromorphic_event_backend.preprocessing.waveform_preprocessing import (
    align_channel_phase,
    detect_waveform_spikes,
    preprocess_waveform_segment,
)
from neuromorphic_event_backend.schemas import metadata_from_mapping, validate_waveforms


def canonical_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp_us": [0, 100, 100, 200, 300],
            "x": [1, 1, 1, 2, 3],
            "y": [1, 1, 1, 2, 3],
            "polarity": [1, -1, -1, 1, -1],
            "sample_id": [0] * 5,
            "run_id": ["r"] * 5,
            "recording_id": ["rec"] * 5,
            "label": [0, 0, 0, 1, 1],
            "anomaly_type": ["normal", "normal", "normal", "burst", "burst"],
        }
    )


def canonical_waveforms() -> pd.DataFrame:
    time = np.arange(100) * 1000
    return pd.DataFrame(
        {
            "timestamp_us": time,
            "vin_v": np.sin(np.arange(100) / 10),
            "out1_v": np.sin(np.arange(100) / 8),
            "out2_v": np.cos(np.arange(100) / 8),
            "sample_id": 0,
            "run_id": "r",
            "recording_id": "rec",
            "label": 0,
            "anomaly_type": "normal",
            "operating_voltage_v": 4.3,
        }
    )


def test_config_and_metadata_roundtrip(tmp_path) -> None:
    path = tmp_path / "config.yaml"
    save_yaml({"random_seed": 4, "nested": {"value": 2}}, path)
    loaded = load_config(path)
    assert loaded["nested"]["value"] == 2
    assert len(config_digest(loaded)) == 64
    set_random_seed(5)
    first = np.random.random()
    set_random_seed(5)
    assert np.random.random() == first
    metadata = {
        "sample_rate_hz": 1000,
        "event_sensor_resolution": [32, 32],
        "window_size_ms": 50,
        "window_stride_ms": 25,
        "operating_voltage_v": None,
        "input_pulse_width_us": None,
        "input_pulse_interval_us": None,
        "circuit_condition": "demo",
        "device_id": "none",
        "measurement_date": "2026-07-19",
        "data_source": "synthetic",
        "is_synthetic": True,
    }
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    assert load_metadata(metadata_path).is_synthetic
    assert metadata_from_mapping(metadata).data_source == "synthetic"


def test_event_io_and_representations(tmp_path) -> None:
    events = canonical_events()
    parquet = tmp_path / "events.parquet"
    csv = tmp_path / "events.csv"
    save_events(events, parquet)
    save_events(events, csv)
    assert len(load_events(parquet, (8, 8))) == 5
    assert len(load_events(csv, (8, 8))) == 5
    cleaned = preprocess_events(events, (8, 8))
    assert len(cleaned) == 4
    assert event_frame(cleaned, (8, 8)).shape == (8, 8)
    assert voxel_grid(cleaned, (8, 8), bins=3).shape == (3, 8, 8)
    surface = time_surface(cleaned, (8, 8), decay_us=1000)
    assert 0 < surface.max() <= 1


def test_waveform_io_preprocessing_and_normalization(tmp_path) -> None:
    waveforms = validate_waveforms(canonical_waveforms())
    path = tmp_path / "waveforms.parquet"
    save_waveforms(waveforms, path)
    loaded = load_waveforms(path)
    assert {"v_supply_v", "i_supply_a", "power_w"}.issubset(loaded.columns)
    outputs = preprocess_waveform_segment(
        loaded,
        sample_rate_hz=1000,
        config={"remove_dc": True, "lowpass_hz": 100, "bandpass_hz": None},
    )
    assert {"unfiltered", "filtered"} == set(outputs)
    values = np.zeros(50)
    values[25] = 100
    assert detect_waveform_spikes(values).sum() == 1
    aligned, lag = align_channel_phase(
        np.sin(np.arange(100) / 8), np.roll(np.sin(np.arange(100) / 8), 3)
    )
    assert len(aligned) == 100
    assert isinstance(lag, int)
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 4.0, 4.0]})
    normalizer = TrainingStandardizer()
    transformed = normalizer.fit_transform_train(frame, ["a", "b"])
    assert abs(transformed["a"].mean()) < 1e-12


def test_oscilloscope_adapter(tmp_path) -> None:
    source = tmp_path / "scope.csv"
    pd.DataFrame(
        {
            "Time": np.arange(20) * 0.001,
            "CH1": [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            "CH2": np.linspace(0, 1, 20),
            "CH3": np.linspace(1, 0, 20),
            "CH4": np.full(20, 0.001),
        }
    ).to_csv(source, index=False)
    config = {
        "columns": {
            "time": "Time",
            "input": "CH1",
            "out1": "CH2",
            "out2": "CH3",
            "supply_current": "CH4",
        },
        "time_unit": "s",
        "delimiter": "auto",
        "trigger_threshold": 0.5,
        "trigger_refractory_period_us": 1000,
        "sync_offset_us": 10,
    }
    result = adapt_oscilloscope_files([source], config)
    assert result["recording_id"].nunique() >= 2
    assert result["i_supply_a"].notna().all()


def test_evaluation_statistics_and_regimes() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = anomaly_metrics(labels, scores, 0.5, observation_minutes=1)
    assert metrics["auprc"] == 1.0
    delays = detection_delays_ms(
        np.array([10, 20, 30, 40]), labels, scores, 0.5, np.array([0, 0, 25, 25])
    )
    assert delays.tolist() == [0.005, 0.015]
    multi = regime_metrics(["stable", "periodic"], ["stable", "periodic"])
    assert multi["macro_f1"] == 1.0
    low, high = bootstrap_confidence_interval(np.array([1.0, 2.0, 3.0]), n_resamples=100)
    assert low <= 2 <= high
    latency = latency_summary([1, 2, 3])
    assert latency["latency_p50"] == 2
    test = paired_wilcoxon(np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.4, 0.6]))
    assert test["paired_n"] == 3
    assert (
        classify_regime_from_features(
            {
                "out1_peak_to_peak": 0.01,
                "out1_spectral_entropy": 1.0,
                "out1_permutation_entropy": 0.2,
                "out1_harmonic_ratio": 0.1,
            }
        )
        == "stable"
    )
    assert classify_regime_from_features({}) == "unknown"


def test_model_serialization_stream_and_agent(tmp_path) -> None:
    features = np.array([[0.0], [0.1], [0.9], [1.0]])
    labels = np.array([0, 0, 1, 1])
    model = build_classical_model(
        "logistic_regression", {"models": {"logistic_regression": {"max_iter": 100}}}, 3
    )
    model.fit(features, labels)
    scores = model_score(model, features)
    assert scores[0] < scores[-1]
    assert parameter_count(model, 1) == 2
    bundle_path = tmp_path / "model.joblib"
    save_model_bundle({"model": model, "value": 3}, bundle_path)
    assert load_model_bundle(bundle_path)["value"] == 3
    assumptions = {
        "event_bytes": 8,
        "feature_dtype_bytes": 4,
        "packet_header_bytes": 12,
        "anomaly_packet_fields": 7,
    }
    detector = OnlineDetector(None, 0.5, (48, 48), assumptions)
    processor = StreamProcessor(detector, window_us=100, stride_us=50)
    first = processor.push({"timestamp_us": 0, "x": 1, "y": 1, "polarity": 1})
    second = processor.push({"timestamp_us": 20, "x": 2, "y": 2, "polarity": -1})
    third = processor.push({"timestamp_us": 60, "x": 3, "y": 3, "polarity": 1})
    assert first is not None and second is None and third is not None
    message = to_agent_message(third, [3, 3])
    assert message["type"] == "visual_anomaly"
