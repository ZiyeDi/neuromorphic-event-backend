# Agent interface

`POST /infer/window` accepts a list of `timestamp_us`, `x`, `y`, and `polarity` events.
`POST /infer/file` accepts a server-local canonical event path. `GET /health`,
`GET /model-info`, and `GET /metrics` expose readiness and latency counters.

The full response includes score, thresholded decision, anomaly type, confidence, regime,
latency, event count, raw/transmitted bytes, compression ratio, hardware energy (nullable),
data source, and inference method. The compact adapter emits:

```json
{"type":"visual_anomaly","time":1285000,"state":"phase_slip","score":0.91,"location":[42,36],"urgency":"medium"}
```

The service does not call an LLM and contains no commercial API key. Authentication,
rate limiting, and transport security belong at the deployment boundary.

