# Architecture

The pipeline has four boundaries:

1. **Immutable input:** event tables, oscilloscope files, and experiment metadata.
2. **Deterministic preparation:** validation, synchronization, recording-local windows,
   and group splits.
3. **Representation and modeling:** raw event tensor, software event statistics,
   Out1/Out2 dynamics, or fusion; identical estimators and validation thresholds.
4. **Evidence and serving:** raw repeat metrics, manifests, plots, model bundle, streaming
   detector, and Agent JSON.

Configuration is YAML. Every report records the resolved config digest, random seeds,
input hashes, package versions, split groups, and Git commit. Surrogate code is isolated
under `datasets/surrogate_circuit.py` so measured pipelines do not silently invoke it.

The API loads a serialized bundle containing model, imputer, ordered feature names,
threshold, representation, config, commit, and data source. A missing optional bundle
does not crash health checks; demo fallback output is explicitly labeled unvalidated.

