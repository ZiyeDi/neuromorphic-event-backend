"""Training-only feature normalization."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TrainingStandardizer:
    """Standardize numeric features using statistics fitted on training rows only."""

    def __init__(self) -> None:
        self.columns: list[str] = []
        self.mean_: pd.Series | None = None
        self.scale_: pd.Series | None = None

    def fit(self, frame: pd.DataFrame, columns: list[str]) -> TrainingStandardizer:
        """Fit means and scales from the provided training frame."""
        self.columns = list(columns)
        numeric = frame[self.columns].replace([np.inf, -np.inf], np.nan)
        self.mean_ = numeric.mean()
        self.scale_ = numeric.std(ddof=0).replace(0, 1).fillna(1)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply frozen training statistics."""
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("TrainingStandardizer has not been fitted")
        result = frame.copy()
        result[self.columns] = (result[self.columns] - self.mean_) / self.scale_
        return result

    def fit_transform_train(self, frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Fit and transform the same training frame."""
        return self.fit(frame, columns).transform(frame)
