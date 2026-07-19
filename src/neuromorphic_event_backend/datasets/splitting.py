"""Group-aware dataset splits and leakage checks."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


def grouped_train_validation_test_split(
    windows: pd.DataFrame,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
    group_column: str = "recording_id",
) -> pd.DataFrame:
    """Assign entire recordings to train, validation, or test."""
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Split fractions must be positive and sum to less than one")
    result = windows.copy()
    groups = result[group_column]
    outer = GroupShuffleSplit(n_splits=1, train_size=train_fraction, random_state=random_seed)
    train_index, remainder_index = next(outer.split(result, result["label"], groups))
    remainder = result.iloc[remainder_index]
    validation_share = validation_fraction / (1 - train_fraction)
    inner = GroupShuffleSplit(n_splits=1, train_size=validation_share, random_state=random_seed + 1)
    validation_local, test_local = next(
        inner.split(remainder, remainder["label"], remainder[group_column])
    )
    result["split"] = ""
    result.iloc[train_index, result.columns.get_loc("split")] = "train"
    result.iloc[remainder_index[validation_local], result.columns.get_loc("split")] = "validation"
    result.iloc[remainder_index[test_local], result.columns.get_loc("split")] = "test"
    assert_no_group_leakage(result, group_column)
    return result


def assert_no_group_leakage(split_frame: pd.DataFrame, group_column: str = "recording_id") -> None:
    """Raise if any group appears in more than one split."""
    counts = split_frame.groupby(group_column)["split"].nunique()
    leaked = counts[counts > 1].index.tolist()
    if leaked:
        raise ValueError(f"Group leakage detected for {group_column}: {leaked[:10]}")


def group_kfold_assignments(
    windows: pd.DataFrame, n_splits: int = 5, group_column: str = "recording_id"
) -> list[tuple[list[int], list[int]]]:
    """Return reproducible GroupKFold train/test indices."""
    splitter = GroupKFold(n_splits=n_splits)
    return [
        (train.tolist(), test.tolist())
        for train, test in splitter.split(windows, windows["label"], windows[group_column])
    ]
