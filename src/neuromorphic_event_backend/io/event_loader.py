"""Event stream loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from neuromorphic_event_backend.schemas import validate_events


def load_events(path: str | Path, resolution: tuple[int, int] | None = None) -> pd.DataFrame:
    """Load CSV, Parquet, NPZ, or HDF5 events into the canonical schema."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".parquet":
        frame = pd.read_parquet(source)
    elif suffix == ".csv":
        frame = pd.read_csv(source)
    elif suffix == ".npz":
        archive = np.load(source, allow_pickle=False)
        frame = pd.DataFrame({key: archive[key] for key in archive.files})
    elif suffix in {".h5", ".hdf5"}:
        frame = pd.read_hdf(source)
    else:
        raise ValueError(f"Unsupported event format: {suffix}")
    return validate_events(frame, resolution)


def save_events(frame: pd.DataFrame, path: str | Path) -> None:
    """Save canonical events as Parquet or CSV."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".csv":
        frame.to_csv(target, index=False)
    elif target.suffix.lower() == ".parquet":
        frame.to_parquet(target, index=False)
    else:
        raise ValueError("Event output must be .csv or .parquet")
