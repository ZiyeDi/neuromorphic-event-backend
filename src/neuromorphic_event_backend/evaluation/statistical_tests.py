"""Paired comparisons across identical seeds and splits."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def paired_wilcoxon(baseline: np.ndarray, circuit: np.ndarray) -> dict[str, float]:
    """Compare paired seed-level scores using a two-sided signed-rank test."""
    first = np.asarray(baseline, dtype=float)
    second = np.asarray(circuit, dtype=float)
    valid = np.isfinite(first) & np.isfinite(second)
    if valid.sum() < 2 or np.allclose(first[valid], second[valid]):
        return {"statistic": np.nan, "p_value": np.nan, "paired_n": float(valid.sum())}
    statistic, p_value = wilcoxon(first[valid], second[valid])
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "paired_n": float(valid.sum()),
    }
