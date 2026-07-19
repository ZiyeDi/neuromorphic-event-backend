# Leakage prevention

- Split by `run_id`, `recording_id`, or experiment batch, never by shuffled windows.
- Verify each group belongs to exactly one split.
- Fit normalization, imputation, feature selection, and calibration on training only.
- Select thresholds on validation only.
- Do not derive regime labels from operating voltage and then include voltage as a feature.
- Do not allow future-window state into `previous_window_state`.
- Do not filter away labeled anomalies based on their labels.
- Keep test labels unavailable to model selection and rerun decisions.
- Preserve a split manifest so every metric can be audited.

The unit suite includes an explicit group-overlap failure check. Any detected leakage is a
hard error, not a warning.

