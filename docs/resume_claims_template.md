# Resume claim template

Populate numerical fields only from a traceable **measured-data** run. Do not populate
hardware numbers from a synthetic report.

- Built an end-to-end backend validation pipeline for an NbO₂–floating-gate neuromorphic
  feedback circuit, integrating event streams, dual-channel dynamics, anomaly detection,
  group-aware evaluation, and an Agent-facing interface.
- Under the same `{model_name}` classifier and fixed recording-level split, measured
  circuit features changed AUPRC from `{baseline_auprc}` to `{circuit_auprc}` and reduced
  transmitted payload by `{bandwidth_reduction_percent}%` across `{independent_groups}`
  independent groups.
- Implemented sliding-window inference with measured sensor-to-decision latency p50
  `{latency_p50_ms}` ms and p95 `{latency_p95_ms}` ms.
- Measured hardware energy/event was `{energy_per_event}` using `{measurement_method}`.
  **Delete this bullet when measured supply data are unavailable.**

Required source fields: report path, Git commit, config digest, data manifest hash, split
manifest, seeds, mean/SD, confidence interval, and measurement date.

