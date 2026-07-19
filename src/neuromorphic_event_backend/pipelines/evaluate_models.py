"""Report loading for completed experiments."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_metrics(run_dir: str | Path) -> pd.DataFrame:
    """Load traceable raw metrics from one run directory."""
    return pd.read_csv(Path(run_dir) / "metrics.csv")
