"""Experiment metadata loading."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from neuromorphic_event_backend.schemas import ExperimentMetadata, metadata_from_mapping


def load_metadata(path: str | Path) -> ExperimentMetadata:
    """Load and validate JSON or YAML experiment metadata."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        if source.suffix.lower() == ".json":
            data = json.load(handle)
        else:
            data = yaml.safe_load(handle)
    return metadata_from_mapping(data)
