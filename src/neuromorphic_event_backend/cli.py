"""Unified command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich import print as rich_print

from neuromorphic_event_backend.api.app import create_app
from neuromorphic_event_backend.config import load_config
from neuromorphic_event_backend.io.event_loader import load_events
from neuromorphic_event_backend.io.oscilloscope_adapter import adapt_oscilloscope_files
from neuromorphic_event_backend.io.waveform_loader import save_waveforms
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
        load_events(event_path)
        pattern = options["waveform_glob"]
        waveform_paths = sorted(root.glob(pattern))
        if not waveform_paths:
            raise typer.BadParameter(f"No oscilloscope files match: {root / pattern}")
        waveforms = adapt_oscilloscope_files(waveform_paths, options)
        target = root / options.get("processed_dir", "data/processed") / "waveforms.parquet"
        save_waveforms(waveforms, target)
        rich_print(f"Prepared measured waveforms: {target}")
    else:
        prepared = prepare_demo_data(options)
        rich_print(f"Prepared data: {prepared['output_dir']}")


@app.command("extract-features")
def extract_features(config: Annotated[Path, typer.Option(exists=True)]) -> None:
    """Extract four feature representations from prepared demo inputs."""
    stage_options = load_config(config)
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
    feature_path = root / "data" / "demo" / f"features_{representation}.parquet"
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
