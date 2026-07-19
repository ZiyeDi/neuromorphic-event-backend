# Neuromorphic Event-Sensing Backend Validation

[中文说明](README_CN.md)

> **Scientific boundary:** every bundled demo result is synthetic and is not experimental evidence. The software surrogate is not an NbO₂ device model. Hardware energy/event remains `N/A` until measured supply voltage/current or measured average power is supplied.

## Motivation and scientific question

This repository tests a concrete systems hypothesis: can a state-dependent nonlinear
NbO₂–floating-gate inhibitory-feedback circuit amplify subtle temporal changes in a
dynamic visual event stream, so that a backend preserves or improves anomaly detection
while transmitting fewer bytes and reducing decision latency? The repository is an
evidence pipeline, not a pre-written claim. It compares raw events, software event
features, measured circuit features, and their fusion under identical group splits and
matched classifiers.

The intended hardware has a visual-pulse input and two measured outputs, Out1 and Out2.
Operating voltage is an analysis variable, never a shortcut label for a dynamical regime.
Regime prediction is based on waveform features.

## System architecture

```mermaid
flowchart LR
  A["Event stream or visual pulses"] --> B["Validation and grouped windows"]
  A --> C["NbO₂ feedback circuit"]
  C --> D["Measured Out1 and Out2"]
  B --> E["Raw and software event representations"]
  D --> F["Waveform, spectral, nonlinear, coupling features"]
  E --> G["Matched anomaly models"]
  F --> G
  G --> H["Validation-only threshold"]
  H --> I["Anomaly decision and Agent JSON"]
  I --> J["AUPRC, latency, compression, measured energy"]
  K["Synthetic event camera + explicit surrogate"] -. "software tests only" .-> B
  K -. "software tests only" .-> F
```

## 30-second overview

- Generates periodic moving visual patterns with ten configurable micro-anomalies.
- Converts log-intensity changes to ON/OFF events using a contrast threshold.
- Produces an explicitly labeled two-state nonlinear **surrogate** waveform for software tests.
- Extracts event, time-domain, frequency, nonlinear-dynamics, and Out1/Out2 coupling features.
- Uses recording-level train/validation/test splits to prevent adjacent-window leakage.
- Compares four representations with identical Logistic Regression and Random Forest workflows.
- Reports AUPRC first, plus ROC metrics, latency, payload compression, confidence intervals, and provenance.
- Integrates only measured `V(t) × I(t)` or measured average power; otherwise energy is `N/A`.
- Exposes a streaming detector and optional FastAPI Agent interface.

## Five-minute quick start

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
python -m neuromorphic_event_backend.cli generate-demo --config configs/synthetic_demo.yaml
```

### Linux or macOS

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
make test
make demo
```

The final command creates `data/demo/` and an independent report under
`reports/runs/<timestamp>_synthetic_periodic_demo/`.

## Representations and fairness

| Representation | Input | Purpose |
|---|---|---|
| `raw_event` | Coarse polarity-separated event tensor | Direct event baseline |
| `software_event_features` | Counts, timing, polarity, spatial and entropy features | Software baseline |
| `circuit_features` | Out1/Out2 time, spectral, nonlinear and coupling features | Circuit representation |
| `circuit_event_fusion` | Event plus circuit features | Fusion representation |

Every representation uses the same recording-level split, imputation policy, validation
threshold selection, model family, and seed. Labels are never inputs to extraction,
normalization, or feature selection.

## Supported anomalies

`phase_slip`, `missing_cycle`, `speed_drift`, `abrupt_speed_change`, `spatial_shift`,
`occlusion`, `event_burst`, `event_dropout`, `polarity_imbalance`, and
`amplitude_perturbation`.

## Data formats

Canonical event columns:

```text
timestamp_us, x, y, polarity, sample_id, run_id, recording_id, label, anomaly_type
```

Canonical waveform columns:

```text
timestamp_us, vin_v, out1_v, out2_v, sample_id, run_id, recording_id,
label, anomaly_type, operating_voltage_v, v_supply_v, i_supply_a, power_w
```

Power columns may be empty. Raw measured inputs are read-only; adapters write derived
files to `data/interim/` or `data/processed/`. Parquet is preferred; events also support
CSV, NPZ, and HDF5.

## Commands

```bash
python -m neuromorphic_event_backend.cli generate-demo --config configs/synthetic_demo.yaml
python -m neuromorphic_event_backend.cli prepare --config configs/synthetic_demo.yaml
python -m neuromorphic_event_backend.cli extract-features --config configs/feature_extraction.yaml
python -m neuromorphic_event_backend.cli train --config configs/classical_models.yaml --representation raw_event
python -m neuromorphic_event_backend.cli train --config configs/classical_models.yaml --representation circuit_features
python -m neuromorphic_event_backend.cli evaluate --config configs/classical_models.yaml
python -m neuromorphic_event_backend.cli benchmark --config configs/synthetic_demo.yaml
python -m neuromorphic_event_backend.cli ablation --config configs/synthetic_demo.yaml
python -m neuromorphic_event_backend.cli serve --config configs/online_inference.yaml
```

Equivalent Make targets are `install`, `test`, `lint`, `demo`, `benchmark`, and `serve`.

## Oscilloscope import and real hardware replacement

1. Keep vendor CSV files in `data/raw/oscilloscope/`; Git ignores them.
2. Edit only `configs/measured_data.yaml`: map time, input, Out1, Out2, optional supply
   current, and optional supply voltage columns.
3. Set the time unit, delimiter or auto-detection, skipped header rows, trigger threshold,
   refractory period, and `sync_offset_us`.
4. Run the measured pipeline. The adapter splits rising-edge captures and records each
   source filename.
5. Alignment fails loudly when residual error exceeds the configured tolerance.

To replace the surrogate, provide canonical measured Out1/Out2 rows with matching
`run_id`/`recording_id`. No core feature or model code needs to change. Set
`data_source: measured` and `is_synthetic: false` in metadata. Do not rename a surrogate
file to look measured.

## Metrics

AUPRC is primary because anomalies are imbalanced. Reports also contain AUROC, F1,
precision, recall, specificity, balanced accuracy, MCC, recall at 1%/5% FPR, false
alarms/minute, inference latency, and payload metrics. Five configured seeds produce raw
repeat rows, mean/SD summaries, a bootstrap 95% interval, and paired Wilcoxon tests.

Payload byte assumptions live in `configs/payload_assumptions.yaml`; no byte constant is
hidden in evaluation code. Hardware and backend energy are separate. See
[metrics](docs/metrics.md) and [experiment protocol](docs/experiment_protocol.md).

## Agent API

```bash
python -m neuromorphic_event_backend.cli serve --config configs/online_inference.yaml
```

Endpoints: `POST /infer/window`, `POST /infer/file`, `GET /health`, `GET /model-info`,
and `GET /metrics`. The API returns a structured sensor decision and can be converted to
a compact `visual_anomaly` message. It contains no LLM API key and does not require an
external model. If no checkpoint exists, the API identifies its fallback as
`synthetic_demo_heuristic_not_validated`.

## Result directory

Each run stores the resolved configuration, environment, Git commit, input hashes, split
groups, feature manifest, raw repeat metrics, predictions, latency, compression, energy
status, statistical tests, figures, and `summary.md`. Figures are exported as PNG, SVG,
and PDF by the full configuration. The synthetic report always carries the warning:

> Synthetic demonstration — not experimental evidence.

## Tests and CI

```bash
python -m ruff check .
python -m pytest -q
python -m pytest --cov=src --cov-report=term-missing -q
```

Core coverage excludes pure CLI/report orchestration, visualization, and optional deep
learning import guards; the threshold is 80%. GitHub Actions validates Python 3.10 and
3.11 and runs a small end-to-end demo.

## Current limitations

- The bundled nonlinear surrogate is not fitted to NbO₂ measurements.
- Synthetic metrics cannot demonstrate a hardware accuracy, latency, or energy advantage.
- Regime labels need independently annotated measured waveforms.
- No-feedback ablation requires real captures; the repository does not invent it.
- RAPL/NVML backend energy measurement remains optional and platform-dependent.
- The TCN and GRU modules require the `sequence` extra; classical CPU models are default.

## Roadmap

1. Import synchronized DVS events and measured Out1/Out2 traces.
2. Register device, condition, voltage, and experiment-batch metadata.
3. Validate regime annotations independently of voltage.
4. Run leave-one-condition/voltage-out and robustness studies.
5. Add measured supply traces, then report energy/event.
6. Compare hardware-on and true hardware-no-feedback captures if available.

See [scientific hypothesis](docs/scientific_hypothesis.md),
[architecture](docs/architecture.md), [reproduction](docs/reproduction.md), and
[interpretation boundaries](docs/results_interpretation.md).

