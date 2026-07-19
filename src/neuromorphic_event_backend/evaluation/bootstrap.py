"""Bootstrap confidence intervals."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def bootstrap_confidence_interval(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    random_seed: int = 42,
) -> tuple[float, float]:
    """Return a percentile bootstrap interval."""
    data = np.asarray(values, dtype=float)
    if len(data) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(random_seed)
    estimates = np.empty(n_resamples)
    for index in range(n_resamples):
        estimates[index] = statistic(rng.choice(data, size=len(data), replace=True))
    alpha = (1 - confidence) / 2
    return float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1 - alpha))
