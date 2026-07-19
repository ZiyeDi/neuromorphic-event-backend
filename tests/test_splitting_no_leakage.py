from __future__ import annotations

import pandas as pd

from neuromorphic_event_backend.datasets.splitting import (
    assert_no_group_leakage,
    grouped_train_validation_test_split,
)


def test_group_split_has_no_overlap() -> None:
    frame = pd.DataFrame(
        {
            "recording_id": [f"r{group}" for group in range(12) for _ in range(4)],
            "label": [value for group in range(12) for value in [0, 0, 1, 1]],
        }
    )
    split = grouped_train_validation_test_split(frame, random_seed=3)
    assert set(split["split"]) == {"train", "validation", "test"}
    assert_no_group_leakage(split)
