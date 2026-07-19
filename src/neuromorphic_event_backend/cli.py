"""Unified command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
import uvicorn
from rich import print as rich_print

from neuromorphic_event_backend.api.app import create_app
from neuromorphic_event_backend.config import load_config
from neuromorphic_event_backend.datasets.splitting import grouped_train_validation_test_split
from neuromorphic_event_backend.datasets.windowing import fixed_time_windows
from neuromorphic_event_backend.features.feature_pipeline import build_feature_tables
from neuromorphic_event_backend.io.event_loader import load_events, save_events
from neuromorphic_event_backend.io.metadata_loader import load_metadata
from neuromorphic_event_backend.io.oscilloscope_adapter import adapt_oscilloscope_files
from neuromorphic_event_backend.io.waveform_loader import load_waveforms, save_waveforms
from neuromorphic_event_backend.logging_utils import configure_logging
from neuromorphic_event_backend.pipelines.generate_demo import (
    extract_demo_features,
    prepare_demo_data,
    run_demo,
)
from neuromorphic_event_backend.pipelines.run_ablation import summarize_ablation
from neuromorphic_event_backend.pipelines.train_models import train_prepared_representation

app = typer.Typer(help="Neuromorphic event-sensing backend validation")


def _synthetic_base(config_path: Path) -> dict:
    """Load the sibling synthetic pipeline config for stage-specific commands."""
    base_path = config_path.resolve().parent / "synthetic_demo.yaml"
    if not base_path.exists():
        raise typer.BadParameter(f"Synthetic base configuration not found: {base_path}")
    return load_config(base_path)


@app.command("generate-demo")
def generate_demo(config: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Run the complete synthetic end-to-end demonstration."""
    configure_logging()
    run_dir = run_demo(load_config(config))
    rich_print(f"[green]Synthetic demonstration completed:[/green] {run_dir}")
    rich_print("[yellow]Synthetic demonstration — not experimental evidence.[/yellow]")


@app.command("prepare")
def prepare(config: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Generate, validate, window, and group-split demo inputs."""
    options = load_config(config)
    if options.get("data_source") == "measured":
        root = config.resolve().parent.parent
        event_path = root / options["event_path"]
        if not event_path.exists():
            raise typer.BadParameter(f"Measured event file not found: {event_path}")
        events = load_events(event_path)
        pattern = options["waveform_glob"]
        waveform_paths = sorted(root.glob(pattern))
        if not waveform_paths:
            raise typer.BadParameter(f"No oscilloscope files match: {root / pattern}")
        waveforms = adapt_oscilloscope_files(waveform_paths, options)
        common_recordings = sorted(set(events["recording_id"]) & set(waveforms["recording_id"]))
        if not common_recordings:
            raise typer.BadParameter(
                "No recording_id is shared by events and oscilloscope captures; "
                "use matching IDs before alignment"
            )
        tolerance = float(options.get("alignment_tolerance_us", 100))
        recording_rows = []
        for sample_id, recording_id in enumerate(common_recordings):
            event_part = events.loc[events["recording_id"].eq(recording_id)]
            waveform_part = waveforms.loc[waveforms["recording_id"].eq(recording_id)]
            residual = abs(
                float(event_part["timestamp_us"].min()) - float(waveform_part["timestamp_us"].min())
            )
            if residual > tolerance:
                raise typer.BadParameter(
                    f"Alignment residual for {recording_id} is {residual:.3f} us, "
                    f"above tolerance {tolerance:.3f} us"
                )
            positive = event_part.loc[event_part["label"].eq(1)]
            recording_rows.append(
                {
                    "sample_id": sample_id,
                    "run_id": str(event_part["run_id"].iloc[0]),
                    "recording_id": recording_id,
                    "duration_us": int(
                        min(
                            event_part["timestamp_us"].max(),
                            waveform_part["timestamp_us"].max(),
                        )
                        + 1
                    ),
                    "anomaly_start_us": (
                        float(positive["timestamp_us"].min())
                        if not positive.empty
                        else float("nan")
                    ),
                    "anomaly_type": (
                        str(positive["anomaly_type"].mode().iloc[0])
                        if not positive.empty
                        else "normal"
                    ),
                    "data_source": "measured",
                    "is_synthetic": False,
                    "alignment_residual_us": residual,
                }
            )
        recordings = pd.DataFrame(recording_rows)
        if len(recordings) < 3:
            raise typer.BadParameter(
                "At least three matched recording_id groups are required for train/validation/test"
            )
        windows = fixed_time_windows(
            recordings,
            float(options.get("window_size_ms", 50)),
            float(options.get("window_stride_ms", 25)),
        )
        windows = grouped_train_validation_test_split(
            windows,
            float(options.get("train_fraction", 0.6)),
            float(options.get("validation_fraction", 0.2)),
            int(options.get("random_seed", 42)),
        )
        processed = root / options.get("processed_dir", "data/processed")
        event_target = processed / "events.parquet"
        waveform_target = processed / "waveforms.parquet"
        save_events(events.loc[events["recording_id"].isin(common_recordings)], event_target)
        save_waveforms(
            waveforms.loc[waveforms["recording_id"].isin(common_recordings)],
            waveform_target,
        )
        recordings.to_parquet(processed / "recordings.parquet", index=False)
        windows.to_parquet(processed / "windows.parquet", index=False)
        rich_print(f"Prepared measured data: {processed}")
    else:
        prepared = prepare_demo_data(options)
        rich_print(f"Prepared data: {prepared['output_dir']}")


@app.command("extract-features")
def extract_features(config: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Extract four feature representations from prepared demo inputs."""
    stage_options = load_config(config)
    root = config.resolve().parent.parent
    processed = root / "data" / "processed"
    measured_paths = {
        "events": processed / "events.parquet",
        "waveforms": processed / "waveforms.parquet",
        "windows": processed / "windows.parquet",
    }
    if "data" not in stage_options and all(path.exists() for path in measured_paths.values()):
        measured_config = load_config(config.resolve().parent / "measured_data.yaml")
        metadata = load_metadata(root / measured_config["metadata_path"])
        tables = build_feature_tables(
            load_events(measured_paths["events"]),
            load_waveforms(measured_paths["waveforms"]),
            pd.read_parquet(measured_paths["windows"]),
            tuple(metadata.event_sensor_resolution),
            float(metadata.sample_rate_hz),
            stage_options,
        )
        for name, table in tables.items():
            table.to_parquet(processed / f"features_{name}.parquet", index=False)
        rich_print({name: table.shape for name, table in tables.items()})
        return
    synthetic = stage_options if "data" in stage_options else _synthetic_base(config)
    if "data" not in stage_options:
        synthetic["features"].update(
            {key: value for key, value in stage_options.items() if not key.startswith("_")}
        )
    prepared = prepare_demo_data(synthetic)
    prepared["root"] = config.resolve().parent.parent
    tables = extract_demo_features(synthetic, prepared)
    rich_print({name: table.shape for name, table in tables.items()})


@app.command("train")
def train(
    config: Annotated[Path, typer.Option(exists=True)],
    representation: Annotated[str, typer.Option()] = "software_event_features",
) -> None:
    """Train one classical model on an existing group-split representation."""
    root = config.resolve().parent.parent
    candidates = [
        root / "data" / "processed" / f"features_{representation}.parquet",
        root / "data" / "demo" / f"features_{representation}.parquet",
    ]
    feature_path = next((path for path in candidates if path.exists()), candidates[-1])
    if not feature_path.exists():
        raise typer.BadParameter("Prepare and extract features before training")
    output = root / "checkpoints" / f"{representation}.joblib"
    result = train_prepared_representation(
        feature_path, representation, load_config(config), output
    )
    rich_print({"checkpoint": str(output), "threshold": result["threshold"]})


@app.command("evaluate")
def evaluate(config: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Run a traceable end-to-end evaluation from the supplied configuration."""
    stage_options = load_config(config)
    options = stage_options if "data" in stage_options else _synthetic_base(config)
    if "models" in stage_options:
        options["model"]["names"] = list(stage_options["models"])
        options["model"]["threshold_metric"] = stage_options.get("threshold_metric", "f1")
        options["classical_model_options"] = stage_options
    run_dir = run_demo(options)
    rich_print(f"Evaluation report: {run_dir}")


@app.command("benchmark")
def benchmark(config: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Run the full benchmark including latency and compression accounting."""
    run_dir = run_demo(load_config(config))
    rich_print(f"Benchmark report: {run_dir}")


@app.command("ablation")
def ablation(config: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Run the benchmark and summarize event, circuit, and fusion ablations."""
    options = load_config(config)
    run_dir = run_demo(options)
    output = run_dir / "ablation.csv"
    summarize_ablation(run_dir / "metrics.csv", output)
    rich_print(f"Ablation summary: {output}")


@app.command("serve")
def serve(config: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Start the optional Agent-facing FastAPI service."""
    options = load_config(config)
    uvicorn.run(
        create_app(options),
        host=str(options.get("host", "127.0.0.1")),
        port=int(options.get("port", 8000)),
    )


if __name__ == "__main__":
    app()
