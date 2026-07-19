# Anomaly definitions

| Name | Synthetic intervention | Measured-data label requirement |
|---|---|---|
| phase_slip | abrupt phase offset | independently timed phase discontinuity |
| missing_cycle | suppress one cycle | missing expected pulse/motion cycle |
| speed_drift | progressively change phase rate | monotonic period change |
| abrupt_speed_change | step in phase rate | timed speed transition |
| spatial_shift | displace activity centroid | independently observed ROI shift |
| occlusion | suppress target visibility | externally verified occlusion interval |
| event_burst | inject dense local events | event-rate burst not caused by acquisition fault |
| event_dropout | remove events | known loss interval/rate |
| polarity_imbalance | suppress one polarity | abnormal ON/OFF balance |
| amplitude_perturbation | small intensity increase | calibrated pulse-amplitude change |

Normal windows use `label=0` and `anomaly_type=normal`. A window becomes positive when it
overlaps a labeled anomaly interval. Label timing must not be inferred from a feature used
for prediction.

