#!/usr/bin/env sh
set -eu
python -m neuromorphic_event_backend.cli prepare --config configs/measured_data.yaml
python -m neuromorphic_event_backend.cli extract-features --config configs/feature_extraction.yaml
python -m neuromorphic_event_backend.cli train --config configs/classical_models.yaml --representation circuit_event_fusion
python -m neuromorphic_event_backend.cli evaluate --config configs/classical_models.yaml

