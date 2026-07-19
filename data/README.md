# Data layout

- `raw/`: immutable measured inputs; ignored by Git except `.gitkeep`.
- `interim/`: adapter and synchronization outputs.
- `processed/`: validated windows and features.
- `demo/`: generated synthetic demonstration artifacts.

Measured data must never be overwritten. Synthetic data is always marked with
`data_source: synthetic` and `is_synthetic: true`.

