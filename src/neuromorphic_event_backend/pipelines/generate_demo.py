"""End-to-end synthetic demonstration pipeline."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from neuromorphic_event_backend.config import config_digest, save_yaml, set_random_seed
from neuromorphic_event_backend.datasets.splitting import grouped_train_validation_test_split
from neuromorphic_event_backend.datasets.surrogate_circuit import simulate_surrogate_waveforms
from neuromorphic_event_backend.datasets.synthetic_periodic import generate_periodic_dataset
from neuromorphic_event_backend.datasets.windowing import fixed_time_windows
from neuromorphic_event_backend.evaluation.anomaly_metrics import anomaly_metrics
from neuromorphic_event_backend.evaluation.bootstrap import bootstrap_confidence_interval
from neuromorphic_event_backend.evaluation.compression import (
    compression_metrics,
    raw_event_transport_metrics,
)
from neuromorphic_event_backend.evaluation.statistical_tests import paired_wilcoxon
from neuromorphic_event_backend.features.feature_pipeline import (
    build_feature_tables,
    feature_columns,
)
from neuromorphic_event_backend.io.event_loader import save_events
from neuromorphic_event_backend.io.waveform_loader import save_waveforms
from neuromorphic_event_backend.models.serialization import save_model_bundle
from neuromorphic_event_backend.models.training import train_classical_experiment
from neuromorphic_event_backend.schemas import validate_events, validate_waveforms
from neuromorphic_event_backend.visualization.event_plots import plot_event_count, plot_event_raster
from neuromorphic_event_backend.visualization.pareto_plots import plot_pareto
from neuromorphic_event_backend.visualization.performance_plots import (
    plot_curves,
    plot_latency,
    plot_representation_metrics,
)
from neuromorphic_event_backend.visualization.waveform_plots import (
    plot_phase_portrait,
    plot_waveforms,
)


def _project_root(config: dict[str, Any]) -> Path:
    return Path(config.get("_config_path", "configs/synthetic_demo.yaml")).resolve().parent.parent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=False, capture_output=True, text=True
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unavailable"


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without an optional tabulate dependency."""
    columns = frame.columns.tolist()
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for row in frame.itertuples(index=False, name=None):
        values = [f"{value:.4f}" if isinstance(value, float) else str(value) for value in row]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *rows])


def prepare_demo_data(config: dict[str, Any]) -> dict[str, Any]:
    """Generate and persist synthetic events, labels, metadata, and surrogate waveforms."""
    root = _project_root(config)
    output_dir = root / config.get("output_dir", "data/demo")
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("random_seed", 42))
    set_random_seed(seed)
    events, recordings = generate_periodic_dataset(config, seed)
    resolution = tuple(map(int, config["data"]["resolution"]))
    events = validate_events(events, resolution)
    waveforms = simulate_surrogate_waveforms(events, recordings, config["surrogate"])
    waveforms = validate_waveforms(waveforms)
    windows = fixed_time_windows(
        recordings,
        float(config["windowing"]["window_size_ms"]),
        float(config["windowing"]["window_stride_ms"]),
    )
    windows = grouped_train_validation_test_split(
        windows,
        float(config["split"]["train_fraction"]),
        float(config["split"]["validation_fraction"]),
        seed,
    )
    event_path = output_dir / "events.parquet"
    recording_path = output_dir / "labels.parquet"
    waveform_path = output_dir / "surrogate_waveforms.parquet"
    window_path = output_dir / "windows.parquet"
    save_events(events, event_path)
    recordings.to_parquet(recording_path, index=False)
    save_waveforms(waveforms, waveform_path)
    windows.to_parquet(window_path, index=False)
    metadata_document = {
        "sample_rate_hz": float(config["surrogate"]["sample_rate_hz"]),
        "event_sensor_resolution": list(resolution),
        "window_size_ms": float(config["windowing"]["window_size_ms"]),
        "window_stride_ms": float(config["windowing"]["window_stride_ms"]),
        "operating_voltage_v": None,
        "input_pulse_width_us": None,
        "input_pulse_interval_us": None,
        "circuit_condition": "software_surrogate_only",
        "device_id": "none_synthetic_demo",
        "measurement_date": datetime.now(timezone.utc).date().isoformat(),
        "data_source": "synthetic",
        "is_synthetic": True,
        "random_seed": seed,
        "notes": "Synthetic demonstration — not experimental evidence. Surrogate is not an NbO2 compact model.",
    }
    save_yaml(metadata_document, output_dir / "metadata.yaml")
    save_yaml(config, output_dir / "generation_config.yaml")
    return {
        "root": root,
        "output_dir": output_dir,
        "events": events,
        "recordings": recordings,
        "waveforms": waveforms,
        "windows": windows,
        "paths": {
            "events": event_path,
            "recordings": recording_path,
            "waveforms": waveform_path,
            "windows": window_path,
        },
    }


def extract_demo_features(
    config: dict[str, Any], prepared: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    """Extract and persist four matched-window feature representations."""
    tables = build_feature_tables(
        prepared["events"],
        prepared["waveforms"],
        prepared["windows"],
        tuple(map(int, config["data"]["resolution"])),
        float(config["surrogate"]["sample_rate_hz"]),
        config["features"],
    )
    for name, table in tables.items():
        table.to_parquet(prepared["output_dir"] / f"features_{name}.parquet", index=False)
    return tables


def _event_counts(events: pd.DataFrame, windows: pd.DataFrame) -> dict[int, int]:
    counts: dict[int, int] = {}
    groups = {
        recording_id: np.sort(group["timestamp_us"].to_numpy())
        for recording_id, group in events.groupby("recording_id", sort=False)
    }
    for window in windows.itertuples(index=False):
        times = groups.get(window.recording_id, np.array([]))
        counts[int(window.window_id)] = int(
            np.searchsorted(times, window.end_us, side="left")
            - np.searchsorted(times, window.start_us, side="left")
        )
    return counts


def run_demo(config: dict[str, Any]) -> Path:
    """Run the complete synthetic benchmark and return the run directory."""
    prepared = prepare_demo_data(config)
    tables = extract_demo_features(config, prepared)
    root = prepared["root"]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (
        root
        / config.get("report_root", "reports/runs")
        / f"{timestamp}_{config.get('experiment_name', 'demo')}"
    )
    figure_dir = run_dir / "figures"
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(config, run_dir / "config.yaml")
    commit = _git_commit(root)
    (run_dir / "git_commit.txt").write_text(commit + "\n", encoding="utf-8")
    packages = {}
    for package in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "pyarrow"]:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "git_commit": commit,
        "config_sha256": config_digest(config),
    }
    (run_dir / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    data_manifest = {
        name: {
            "path": str(path.relative_to(root)),
            "sha256": _sha256(path),
            "bytes": path.stat().st_size,
        }
        for name, path in prepared["paths"].items()
    }
    (run_dir / "data_manifest.json").write_text(
        json.dumps(data_manifest, indent=2), encoding="utf-8"
    )
    split_manifest = {
        split: sorted(
            prepared["windows"]
            .loc[prepared["windows"]["split"].eq(split), "recording_id"]
            .unique()
            .tolist()
        )
        for split in ["train", "validation", "test"]
    }
    (run_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )
    feature_manifest = {
        name: {"columns": feature_columns(table), "input_dimension": len(feature_columns(table))}
        for name, table in tables.items()
    }
    (run_dir / "feature_manifest.json").write_text(
        json.dumps(feature_manifest, indent=2), encoding="utf-8"
    )

    model_options = {
        "models": {
            "logistic_regression": {"max_iter": 2000, "class_weight": "balanced"},
            "random_forest": {"n_estimators": 120, "max_depth": 8, "class_weight": "balanced"},
        },
        "threshold_metric": config["model"].get("threshold_metric", "f1"),
    }
    supplied_model_options = config.get("classical_model_options")
    if supplied_model_options:
        model_options = supplied_model_options
    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    best: dict[str, Any] | None = None
    best_auprc = -np.inf
    for representation, table in tables.items():
        for model_name in config["model"]["names"]:
            for seed in config["model"]["seeds"]:
                result = train_classical_experiment(table, model_name, model_options, int(seed))
                duration_minutes = (
                    result["test_frame"]["end_us"] - result["test_frame"]["start_us"]
                ).sum() / 60_000_000
                metrics = anomaly_metrics(
                    result["test_labels"],
                    result["test_scores"],
                    result["threshold"],
                    duration_minutes,
                )
                row = {
                    "representation": representation,
                    "model": model_name,
                    "seed": int(seed),
                    **metrics,
                    "threshold": result["threshold"],
                    "training_seconds": result["training_seconds"],
                    "inference_latency_ms_per_window": result["inference_latency_ms_per_window"],
                    "input_dimension": result["input_dimension"],
                    "parameter_count": result["parameter_count"],
                }
                metric_rows.append(row)
                predictions = result["test_frame"][
                    [
                        "window_id",
                        "run_id",
                        "recording_id",
                        "label",
                        "anomaly_type",
                        "start_us",
                        "end_us",
                    ]
                ].copy()
                predictions["score"] = result["test_scores"]
                predictions["predicted_label"] = (
                    result["test_scores"] >= result["threshold"]
                ).astype(int)
                predictions["representation"] = representation
                predictions["model"] = model_name
                predictions["seed"] = int(seed)
                prediction_rows.append(predictions)
                if np.isfinite(metrics["auprc"]) and metrics["auprc"] > best_auprc:
                    best_auprc = metrics["auprc"]
                    best = {
                        **result,
                        "representation": representation,
                        "model_name": model_name,
                        "metrics": metrics,
                    }
    metrics_frame = pd.DataFrame(metric_rows)
    predictions_frame = pd.concat(prediction_rows, ignore_index=True)

    counts = _event_counts(prepared["events"], prepared["windows"])
    payload = config["payload"]
    compression_rows: list[dict[str, Any]] = []
    for representation, table in tables.items():
        feature_count = len(feature_columns(table))
        for window in table.loc[table["split"].eq("test")].itertuples(index=False):
            duration_s = (window.end_us - window.start_us) / 1_000_000
            if representation == "raw_event":
                values = raw_event_transport_metrics(
                    counts[int(window.window_id)], duration_s, payload
                )
                transport_mode = "all_raw_events"
            else:
                values = compression_metrics(
                    counts[int(window.window_id)], feature_count, duration_s, payload
                )
                transport_mode = "window_feature_packet"
            compression_rows.append(
                {
                    "window_id": window.window_id,
                    "representation": representation,
                    "transport_mode": transport_mode,
                    **values,
                }
            )
    reference = tables["software_event_features"]
    for window in reference.loc[reference["split"].eq("test")].itertuples(index=False):
        duration_s = (window.end_us - window.start_us) / 1_000_000
        values = compression_metrics(
            counts[int(window.window_id)],
            0,
            duration_s,
            payload,
            anomalous=bool(window.label),
            anomaly_only=True,
        )
        compression_rows.append(
            {
                "window_id": window.window_id,
                "representation": "anomaly_only",
                "transport_mode": "anomaly_event_packet_only",
                **values,
            }
        )
    compression_frame = pd.DataFrame(compression_rows)
    compression_summary = (
        compression_frame.groupby(["representation", "transport_mode"], as_index=False)
        .agg(
            raw_payload_bytes=("raw_payload_bytes", "sum"),
            transmitted_payload_bytes=("transmitted_payload_bytes", "sum"),
            packets_per_second=("packets_per_second", "mean"),
            events_per_packet=("events_per_packet", "mean"),
            bytes_per_second=("bytes_per_second", "mean"),
        )
        .sort_values("representation")
    )
    compression_summary["compression_ratio"] = np.where(
        compression_summary["transmitted_payload_bytes"] > 0,
        compression_summary["raw_payload_bytes"] / compression_summary["transmitted_payload_bytes"],
        np.inf,
    )
    compression_summary["bandwidth_reduction_percent"] = np.where(
        compression_summary["raw_payload_bytes"] > 0,
        (
            1
            - compression_summary["transmitted_payload_bytes"]
            / compression_summary["raw_payload_bytes"]
        )
        * 100,
        0,
    )
    compression_by_representation = compression_summary.set_index("representation")[
        "compression_ratio"
    ]
    metrics_frame["compression_ratio"] = metrics_frame["representation"].map(
        compression_by_representation
    )
    metrics_frame.to_csv(run_dir / "metrics.csv", index=False)
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics_frame.replace({np.nan: None}).to_dict("records"), indent=2),
        encoding="utf-8",
    )
    predictions_frame.to_parquet(run_dir / "predictions.parquet", index=False)
    compression_frame.to_csv(run_dir / "compression.csv", index=False)
    compression_summary.to_csv(run_dir / "compression_summary.csv", index=False)
    latency_frame = metrics_frame[
        ["representation", "model", "seed", "inference_latency_ms_per_window"]
    ].copy()
    latency_frame.to_csv(run_dir / "latency.csv", index=False)
    pd.DataFrame(
        [
            {
                "component": "hardware_frontend",
                "hardware_energy_per_window": np.nan,
                "hardware_energy_per_event": np.nan,
                "status": "N/A: synthetic data contain no measured voltage/current/power",
            },
            {
                "component": "backend_inference",
                "backend_energy_per_window": np.nan,
                "backend_energy_per_inference": np.nan,
                "status": "N/A: optional RAPL/NVML measurement not enabled",
            },
        ]
    ).to_csv(run_dir / "energy.csv", index=False)

    statistical_rows: list[dict[str, Any]] = []
    for model_name in config["model"]["names"]:
        pivot = metrics_frame.loc[
            metrics_frame["model"].eq(model_name)
            & metrics_frame["representation"].isin(["software_event_features", "circuit_features"])
        ].pivot(index="seed", columns="representation", values="auprc")
        if {"software_event_features", "circuit_features"}.issubset(pivot.columns):
            test = paired_wilcoxon(pivot["software_event_features"], pivot["circuit_features"])
            statistical_rows.append({"model": model_name, "metric": "auprc", **test})
    pd.DataFrame(statistical_rows).to_csv(run_dir / "statistical_tests.csv", index=False)

    if best is None:
        raise RuntimeError("No valid model result was produced")
    bundle = {
        "model": best["model"],
        "imputer": best["imputer"],
        "feature_columns": best["feature_columns"],
        "threshold": best["threshold"],
        "representation": best["representation"],
        "model_name": best["model_name"],
        "config": {key: value for key, value in config.items() if not key.startswith("_")},
        "git_commit": commit,
        "data_source": "synthetic",
    }
    save_model_bundle(bundle, root / "checkpoints" / "best_model.joblib")

    formats = list(config.get("visualization", {}).get("formats", ["png"]))
    dpi = int(config.get("visualization", {}).get("dpi", 180))
    example_recording = (
        prepared["recordings"]
        .loc[prepared["recordings"]["anomaly_type"].eq("phase_slip"), "recording_id"]
        .iloc[0]
    )
    example_events = prepared["events"].loc[
        prepared["events"]["recording_id"].eq(example_recording)
    ]
    example_waveforms = prepared["waveforms"].loc[
        prepared["waveforms"]["recording_id"].eq(example_recording)
    ]
    plot_event_raster(example_events, figure_dir / "event_raster", formats, dpi)
    plot_event_count(example_events, figure_dir / "event_count", formats, dpi)
    plot_waveforms(example_waveforms, figure_dir / "out1_out2_waveforms", formats, dpi)
    plot_phase_portrait(example_waveforms, figure_dir / "phase_portrait", formats, dpi)
    plot_curves(
        best["test_labels"], best["test_scores"], best["threshold"], figure_dir, formats, dpi
    )
    plot_latency(
        latency_frame["inference_latency_ms_per_window"].to_numpy(),
        figure_dir / "latency_distribution",
        formats,
        dpi,
    )
    plot_representation_metrics(metrics_frame, figure_dir / "representation_auprc", formats, dpi)
    pareto = metrics_frame.groupby("representation", as_index=False).agg(
        auprc=("auprc", "mean"),
        compression_ratio=("compression_ratio", "mean"),
        inference_latency_ms_per_window=("inference_latency_ms_per_window", "mean"),
    )
    plot_pareto(pareto, figure_dir, formats, dpi)

    summary_rows = (
        metrics_frame.groupby(["representation", "model"])["auprc"]
        .agg(["mean", "std"])
        .reset_index()
    )
    low, high = bootstrap_confidence_interval(
        metrics_frame.loc[
            metrics_frame["representation"].eq(best["representation"]), "auprc"
        ].to_numpy()
    )
    summary = [
        "# Synthetic demonstration report",
        "",
        "> **Synthetic demonstration — not experimental evidence.** The event stream is generated, and the dual-channel waveform is produced by a software surrogate that is not an NbO₂ compact model.",
        "",
        f"- Git commit: `{commit}`",
        f"- Configuration SHA-256: `{config_digest(config)}`",
        f"- Random seeds: `{config['model']['seeds']}`",
        f"- Best synthetic test AUPRC: `{best_auprc:.4f}` ({best['representation']}, {best['model_name']})",
        f"- Bootstrap 95% CI over available seed/model scores for that representation: `[{low:.4f}, {high:.4f}]`",
        "- Hardware energy/event: `N/A` (no measured supply voltage/current/power)",
        "",
        "## Matched-classifier AUPRC",
        "",
        _markdown_table(summary_rows),
        "",
        "## Interpretation boundary",
        "",
        "These outputs validate software integration, provenance, leakage controls, payload accounting, and analysis code. They do not establish a hardware advantage. Replace the surrogate waveform with measured Out1/Out2 and measured supply data before making circuit claims.",
    ]
    (run_dir / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return run_dir
