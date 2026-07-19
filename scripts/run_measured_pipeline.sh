#!/usr/bin/env sh
set -eu
python -m neuromorphic_event_backend.cli prepare --config configs/measured_data.yaml
python -m neuromorphic_event_backend.cli extract-features --config configs/feature_extraction.yaml
for representation in raw_event software_event_features circuit_features circuit_event_fusion; do
  python -m neuromorphic_event_backend.cli train --config configs/classical_models.yaml --representation "$representation"
done
