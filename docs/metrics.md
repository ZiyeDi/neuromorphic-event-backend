# Metrics

Anomaly metrics are AUROC, AUPRC, F1, precision, recall, specificity, balanced accuracy,
MCC, recall at 1% and 5% FPR, false alarms/minute, and detection delay. AUPRC is primary.
Dynamical-regime metrics are macro F1, balanced accuracy, confusion matrix, and per-class
recall.

Latency separates preprocessing, feature extraction, inference, and sensor-to-decision
time. Report p50/p95/p99 and window/event throughput. Payload accounting reports raw and
transmitted bytes, compression ratio, bandwidth reduction, packets/s, and events/packet.
All byte assumptions are in YAML.

Measured energy uses trapezoid integration of `V(t)I(t)` or measured average power times
duration. Supported output units are J, mJ, µJ/uJ, nJ, and pJ. Zero events or unavailable
power returns null/NaN. Hardware and backend energy are never combined silently.

Across seeds, retain raw rows and report mean, SD, bootstrap 95% CI, and paired Wilcoxon
tests where pairing is valid.

