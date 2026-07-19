# Experiment protocol

1. Freeze data manifest and metadata before modeling.
2. Validate schemas, coordinate ranges, polarity, missing waveform values, and timestamps.
3. Synchronize event and waveform time bases; record residual error.
4. Form 5/10/20/50/100 ms windows within recordings.
5. Assign fixed train/validation/test groups; save the manifest.
6. Fit preprocessing only on training groups.
7. Train matched models for all representations with five fixed seeds.
8. Select thresholds using validation only.
9. Evaluate test once and preserve all predictions.
10. Run Group 5-fold, leave-one-condition-out, and leave-one-voltage-out analyses when
    enough measured groups exist.
11. Sweep timestamp jitter, event dropout, and window length for robustness.
12. Report performance, compression, latency, and measured energy jointly.

If a condition has too few independent groups or lacks both classes, mark that analysis
unavailable; do not fall back to random window splitting.

