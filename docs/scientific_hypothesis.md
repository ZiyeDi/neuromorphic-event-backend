# Scientific hypothesis

Periodic visual motion is useful because normal timing is predictable while a phase slip,
missing cycle, drift, dropout, or small amplitude perturbation can be localized in time.
This makes detection delay and false alarms measurable, unlike a generic image task.

The hypothesis is that a state-dependent nonlinear circuit can map a small input timing
change to a larger change in transient trajectory. Inhibitory feedback may add memory:
the response to a pulse depends on the recent state, not only the current amplitude.
Out1/Out2 therefore may encode anomaly-relevant history more compactly than transmitting
every event.

Classification accuracy alone cannot establish value. An apparent gain can come from a
larger model, leakage, a privileged split, or extra transmitted information. The primary
comparison fixes the classifier and split, then reports AUPRC, sensor-to-decision latency,
payload compression, and measured energy/event together.

Evidence supporting hardware value would require repeated measured Out1/Out2 captures,
independent labels, group-held-out evaluation, a matched software baseline, reduced
payload at comparable or better AUPRC, and measured energy. Synthetic surrogate results
support only software correctness. They cannot prove device gain, energy advantage, or
generality across sensors and chips.

