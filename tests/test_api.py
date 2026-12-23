import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.ml_service import FIELD_ORDER

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def load_direct_metadata():
    with open(ARTIFACTS_DIR / "direct_metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)


def test_health_check():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["n_features"] == 11
        assert len(data["targets"]) == 2


def test_predict_matches_notebook_samples():
    metadata = load_direct_metadata()
    feature_order = metadata["feature_order"]
    samples = metadata["test_samples"]

    with TestClient(app) as client:
        for sample in samples:
            payload = {
                field_name: sample["features"][col_name]
                for field_name, col_name in zip(FIELD_ORDER, feature_order)
            }
            response = client.post("/api/v1/predict", json=payload)
            assert response.status_code == 200
            data = response.json()

            assert abs(data["tensile_modulus"] - sample["expected_modulus_prediction"]) < 1e-3
            assert abs(data["tensile_strength"] - sample["expected_strength_prediction"]) < 1e-3


def test_predict_validation_error():
    metadata = load_direct_metadata()
    feature_order = metadata["feature_order"]
    sample = metadata["test_samples"][0]

    payload = {
        field_name: sample["features"][col_name]
        for field_name, col_name in zip(FIELD_ORDER, feature_order)
    }
    # Нарушаем физические ограничения: угол нашивки > 90 и плотность <= 0
    payload["stitch_angle"] = 120.0
    payload["density"] = -10.0

    with TestClient(app) as client:
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 422


def test_predict_out_of_range_warning():
    metadata = load_direct_metadata()
    feature_order = metadata["feature_order"]
    sample = metadata["test_samples"][0]

    payload = {
        field_name: sample["features"][col_name]
        for field_name, col_name in zip(FIELD_ORDER, feature_order)
    }
    # Физически допустимое, но выходящее за границы train значение
    payload["density"] = 99999.0

    with TestClient(app) as client:
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert len(data["warnings"]) >= 1
