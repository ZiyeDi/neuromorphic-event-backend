#!/usr/bin/env sh
set -eu
python -m neuromorphic_event_backend.cli serve --config configs/online_inference.yaml

