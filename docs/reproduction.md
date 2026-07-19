# Reproduction

Use Python 3.10 or 3.11 in a fresh environment, install `.[dev]`, then run Ruff, pytest,
coverage, and the synthetic demo. The report captures package versions, platform, Git
commit, config digest, data hashes, split groups, feature columns, and random seeds.

```bash
python -m pip install -e '.[dev]'
python -m ruff check .
python -m pytest --cov=src --cov-report=term-missing -q
python -m neuromorphic_event_backend.cli generate-demo --config configs/synthetic_demo.yaml
```

To reproduce a specific run, check out its `git_commit.txt`, use its `config.yaml`, verify
input hashes against `data_manifest.json`, and rerun. Exact numerical equality can vary
slightly across BLAS libraries; compare stored predictions and tolerances, not only a
rounded summary.

