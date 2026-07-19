"""Conservative nonlinear-dynamics estimates with minimum-length guards."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import pdist, squareform

NONLINEAR_FEATURE_NAMES = [
    "permutation_entropy",
    "sample_entropy",
    "approximate_entropy",
    "autocorrelation_decay",
    "phase_space_area",
    "recurrence_rate",
    "determinism",
    "largest_lyapunov_proxy",
]


def _downsample(values: np.ndarray, maximum: int = 120) -> np.ndarray:
    if len(values) <= maximum:
        return values
    return values[np.linspace(0, len(values) - 1, maximum).astype(int)]


def _permutation_entropy(values: np.ndarray, order: int = 3) -> float:
    patterns: dict[tuple[int, ...], int] = {}
    for index in range(len(values) - order + 1):
        pattern = tuple(np.argsort(values[index : index + order], kind="stable"))
        patterns[pattern] = patterns.get(pattern, 0) + 1
    probabilities = np.asarray(list(patterns.values()), dtype=float)
    probabilities /= probabilities.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)) / math.log2(math.factorial(order)))


def _template_entropy(values: np.ndarray, approximate: bool) -> float:
    tolerance = 0.2 * np.std(values)
    if tolerance <= 0:
        return 0.0

    def probability(order: int) -> float:
        vectors = np.array([values[i : i + order] for i in range(len(values) - order + 1)])
        distances = np.max(np.abs(vectors[:, None, :] - vectors[None, :, :]), axis=2)
        matches = distances <= tolerance
        if approximate:
            return float(np.mean(matches))
        off_diagonal = matches.sum() - len(matches)
        return float(off_diagonal / max(len(matches) * (len(matches) - 1), 1))

    p2, p3 = probability(2), probability(3)
    if p2 <= 0 or p3 <= 0:
        return np.nan
    return float(-np.log(p3 / p2))


def extract_nonlinear_features(
    values: np.ndarray,
    min_samples: int = 64,
    recurrence_enabled: bool = True,
) -> dict[str, float]:
    """Return nonlinear features or NaN when a defensible estimate is impossible."""
    x = np.asarray(values, dtype=float)
    if len(x) < min_samples or not np.all(np.isfinite(x)) or np.std(x) == 0:
        return {name: np.nan for name in NONLINEAR_FEATURE_NAMES}
    x = _downsample((x - np.mean(x)) / np.std(x))
    autocorrelation = np.correlate(x, x, mode="full")[len(x) - 1 :]
    autocorrelation /= max(autocorrelation[0], 1e-12)
    below = np.flatnonzero(autocorrelation < np.exp(-1))
    decay = float(below[0]) if len(below) else float(len(x))
    embedding = np.column_stack([x[:-1], x[1:]])
    area = float(np.pi * np.sqrt(max(np.linalg.det(np.cov(embedding, rowvar=False)), 0)))
    distances = squareform(pdist(embedding))
    threshold = 0.2 * np.std(embedding)
    recurrence = distances < threshold
    np.fill_diagonal(recurrence, False)
    recurrence_rate = float(recurrence.mean()) if recurrence_enabled else np.nan
    diagonal_pairs = np.logical_and(recurrence[:-1, :-1], recurrence[1:, 1:]).sum()
    determinism = float(diagonal_pairs / max(recurrence.sum(), 1)) if recurrence_enabled else np.nan
    divergence = np.abs(np.diff(x))
    valid = divergence > 1e-9
    if valid.sum() >= 8:
        index = np.arange(len(divergence))[valid]
        lle_proxy = float(
            np.polyfit(index[: min(30, len(index))], np.log(divergence[valid][:30]), 1)[0]
        )
    else:
        lle_proxy = np.nan
    return {
        "permutation_entropy": _permutation_entropy(x),
        "sample_entropy": _template_entropy(x, approximate=False),
        "approximate_entropy": _template_entropy(x, approximate=True),
        "autocorrelation_decay": decay,
        "phase_space_area": area,
        "recurrence_rate": recurrence_rate,
        "determinism": determinism,
        "largest_lyapunov_proxy": lle_proxy,
    }
