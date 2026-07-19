"""Canonical waveform loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from neuromorphic_event_backend.schemas import validate_waveforms


def load_waveforms(path: str | Path) -> pd.DataFrame:
    """Load canonical waveform CSV or Parquet."""
    source = Path(path)
    if source.suffix.lower() == ".parquet":
        frame = pd.read_parquet(source)
    elif source.suffix.lower() == ".csv":
        frame = pd.read_csv(source)
    else:
        raise ValueError(f"Unsupported waveform format: {source.suffix}")
    return validate_waveforms(frame)


def save_waveforms(frame: pd.DataFrame, path: str | Path) -> None:
    """Save canonical waveforms."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".csv":
        frame.to_csv(target, index=False)
    elif target.suffix.lower() == ".parquet":
        frame.to_parquet(target, index=False)
    else:
        raise ValueError("Waveform output must be .csv or .parquet")
