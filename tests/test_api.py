from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
METADATA_PATH = ARTIFACTS_DIR / "feature_metadata.json"


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_predict_matches_notebook_benchmarks() -> None:
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    samples = metadata["test_samples"]
    assert len(samples) > 0, "В feature_metadata.json отсутствуют контрольные примеры"

    with TestClient(app) as client:
        for sample in samples:
            response = client.post("/api/v1/predict", json=sample["features"])
            assert response.status_code == 200, response.text
            body = response.json()

            api_pred = body["matrix_filler_ratio"]
            expected_pred = sample["expected_nn_prediction"]
            assert abs(api_pred - expected_pred) < 1e-3, (
                f"Расхождение на примере #{sample['sample_id']}: "
                f"API={api_pred}, Notebook={expected_pred}"
            )


def test_predict_validation_error_on_negative_value() -> None:
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    invalid_payload = dict(metadata["test_samples"][0]["features"])
    invalid_payload["Плотность, кг/м3"] = -100.0

    with TestClient(app) as client:
        response = client.post("/api/v1/predict", json=invalid_payload)
        assert response.status_code == 422


def test_predict_returns_range_warning_for_out_of_bounds() -> None:
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    out_of_bounds_payload = dict(metadata["test_samples"][0]["features"])
    out_of_bounds_payload["Плотность, кг/м3"] = 99999.0

    with TestClient(app) as client:
        response = client.post("/api/v1/predict", json=out_of_bounds_payload)
        assert response.status_code == 200
        body = response.json()
        assert len(body["warnings"]) >= 1
        assert any(w["feature"] == "Плотность, кг/м3" for w in body["warnings"])
