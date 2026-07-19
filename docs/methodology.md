# Methodology

The synthetic benchmark renders a periodic moving Gaussian target and weak stripe field.
An event is emitted when pixel log-intensity change crosses a configured contrast
threshold. Timestamp jitter, background activity, dropout, motion period, amplitude,
noise, and seed are explicit. Ten anomaly mechanisms are inserted only after a configured
start time.

For software integration, event-rate drive enters a configurable two-state nonlinear
oscillator. Its outputs are named surrogate Out1/Out2 and are never treated as measured
NbO₂ behavior.

Time windows never cross recordings. Train/validation/test membership is assigned by
recording. Feature extraction receives signal columns and window boundaries, not labels.
Imputation is fit on training data. The anomaly threshold is selected on validation data;
test data is evaluated once.

Primary evidence is the same-model comparison among four representations across five
seeds. AUPRC is primary, with latency and payload trade-offs reported in parallel.

