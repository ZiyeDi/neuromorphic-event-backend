# Oscilloscope CSV import

Configure vendor headers rather than editing code:

```yaml
columns:
  time: Time
  input: CH1
  out1: CH2
  out2: CH3
  supply_current: CH4
  supply_voltage: CH5
time_unit: s
skip_rows: 0
delimiter: auto
trigger_threshold: 0.5
trigger_refractory_period_us: 1000
sync_offset_us: 0
```

The adapter auto-detects common delimiters, converts seconds/milliseconds/microseconds to
microseconds, merges files, detects rising edges, enforces a refractory period, splits
recordings, and retains `source_file`. Missing mapped columns produce a named error.
Derived canonical data belongs in `data/interim/` or `data/processed/`; vendor files are
never overwritten.

