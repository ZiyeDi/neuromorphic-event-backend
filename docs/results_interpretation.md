# Results interpretation

## Claims that measured evidence could support

“Under the same Logistic Regression classifier and group split, measured circuit features
achieved higher test AUPRC than software event features while transmitting fewer bytes.”

This claim requires measured Out1/Out2 data, identical independent groups, raw repeat
results, and a payload definition. Energy language additionally requires measured supply
data.

## Claims synthetic results cannot support

- The circuit is lower energy than all event cameras or neuromorphic chips.
- A surrogate AUPRC improvement is a device improvement.
- Voltage-specific behavior generalizes to new devices or conditions.
- A software-disabled feedback term is equivalent to measured no-feedback hardware.

Synthetic results validate the generator, preprocessing, feature code, split controls,
model comparison, report production, and API. When measured evidence is absent, report
hardware energy as `N/A` and keep resume/publication claims qualitative.

