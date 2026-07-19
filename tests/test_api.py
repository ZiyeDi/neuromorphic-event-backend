from __future__ import annotations

from fastapi.testclient import TestClient

from neuromorphic_event_backend.api.app import create_app


def test_api_health_and_demo_inference(tmp_path) -> None:
    app = create_app(
        {
            "model_path": str(tmp_path / "missing.joblib"),
            "payload_config": str(tmp_path / "missing.yaml"),
        }
    )
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False
    response = client.post(
        "/infer/window",
        json={
            "data_source": "synthetic",
            "events": [{"timestamp_us": 10, "x": 1, "y": 1, "polarity": 1}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["hardware_energy_per_event_nj"] is None
    assert body["inference_method"] == "synthetic_demo_heuristic_not_validated"
