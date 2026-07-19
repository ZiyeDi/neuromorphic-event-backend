# Data format

## Events

Required: `timestamp_us`, `x`, `y`, `polarity`, `sample_id`, `run_id`,
`recording_id`, `label`, `anomaly_type`. Timestamps are integer microseconds; polarity
may enter as 0/1 or -1/+1 and is normalized to -1/+1. Coordinates are checked against
metadata resolution. Normal rows use label 0 and anomaly type `normal`.

## Waveforms

Required core columns: `timestamp_us`, `vin_v`, `out1_v`, `out2_v`, `sample_id`,
`run_id`, `recording_id`, `label`, `anomaly_type`, and `operating_voltage_v`.
Optional measured energy columns are `v_supply_v`, `i_supply_a`, and `power_w`; absent
values remain null rather than being synthesized.

## Metadata

Each experiment records sample rate, resolution, window size/stride, operating voltage,
pulse width/interval, circuit condition, device ID, measurement date, data source,
`is_synthetic`, notes, and random seed where applicable. Use one metadata document per
run or batch, and keep raw files immutable.

