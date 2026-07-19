# Hardware integration

1. Export DVS events with stable `run_id` and `recording_id`.
2. Capture Vin, Out1, Out2, and a common trigger. When energy is required, capture supply
   voltage and current on the same time base or provide a measured average power.
3. Record device, voltage, feedback condition, pulse parameters, sensor resolution, and
   measurement date in metadata.
4. Map oscilloscope columns in `configs/measured_data.yaml` and run the adapter.
5. Inspect trigger residuals before feature extraction. An error above tolerance blocks
   the run.
6. Keep raw data outside Git. Archive it in a controlled repository and preserve hashes.

Operating voltage may be analyzed or held out, but it must not define the predicted
regime. A no-feedback result may be produced only when a real no-feedback capture exists.

