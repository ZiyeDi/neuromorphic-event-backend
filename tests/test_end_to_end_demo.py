from __future__ import annotations

from neuromorphic_event_backend.datasets.splitting import grouped_train_validation_test_split
from neuromorphic_event_backend.datasets.surrogate_circuit import simulate_surrogate_waveforms
from neuromorphic_event_backend.datasets.synthetic_periodic import generate_periodic_dataset
from neuromorphic_event_backend.datasets.windowing import fixed_time_windows
from neuromorphic_event_backend.features.feature_pipeline import build_feature_tables
from neuromorphic_event_backend.models.training import train_classical_experiment


def test_small_end_to_end_chain(small_config: dict) -> None:
    events, recordings = generate_periodic_dataset(small_config, 7)
    waveforms = simulate_surrogate_waveforms(events, recordings, small_config["surrogate"])
    windows = fixed_time_windows(recordings, 50, 50)
    windows = grouped_train_validation_test_split(windows, random_seed=7)
    tables = build_feature_tables(
        events, waveforms, windows, (24, 24), 2000, small_config["features"]
    )
    assert set(tables) == {
        "raw_event",
        "software_event_features",
        "circuit_features",
        "circuit_event_fusion",
    }
    model_config = {
        "models": {"logistic_regression": {"max_iter": 1000, "class_weight": "balanced"}},
        "threshold_metric": "f1",
    }
    result = train_classical_experiment(
        tables["software_event_features"], "logistic_regression", model_config, 7
    )
    assert 0 <= result["threshold"] <= 1
    assert len(result["test_scores"]) == len(result["test_labels"])
