import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from app.schemas import CompositeInput, PredictionResponse


class IQRClipper(BaseEstimator, TransformerMixin):
    """Трансформер клиппинга выбросов по 1.5 * IQR (идентичен классу из ноутбука)."""

    def __init__(self, factor: float = 1.5):
        self.factor = factor

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        q1 = np.percentile(X_arr, 25, axis=0)
        q3 = np.percentile(X_arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lower_, self.upper_)


# Соответствие полей Pydantic-схемы порядку 11 признаков в direct_metadata.json
FIELD_ORDER = [
    "matrix_filler_ratio",
    "density",
    "elastic_modulus",
    "hardener_amount",
    "epoxy_groups",
    "flash_point",
    "surface_density",
    "resin_consumption",
    "stitch_angle",
    "stitch_step",
    "stitch_density",
]


class CompositeMLService:
    def __init__(self, artifacts_dir: Path | str = "artifacts"):
        self.artifacts_dir = Path(artifacts_dir)
        self.modulus_model = None
        self.strength_model = None
        self.metadata: Dict[str, Any] = {}

    def load(self) -> None:
        # Регистрируем IQRClipper в __main__, чтобы joblib корректно загрузил Pipeline из ноутбука
        main_mod = sys.modules.get("__main__")
        if main_mod is not None and not hasattr(main_mod, "IQRClipper"):
            setattr(main_mod, "IQRClipper", IQRClipper)

        metadata_path = self.artifacts_dir / "direct_metadata.json"
        modulus_path = self.artifacts_dir / "modulus_model.joblib"
        strength_path = self.artifacts_dir / "strength_model.joblib"

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.modulus_model = joblib.load(modulus_path)
        self.strength_model = joblib.load(strength_path)

    @property
    def is_loaded(self) -> bool:
        return (
            self.modulus_model is not None
            and self.strength_model is not None
            and bool(self.metadata)
        )

    def get_features_for_ui(self) -> List[Dict[str, Any]]:
        """Возвращает список 11 признаков с диапазонами и именами полей для HTML-формы."""
        ui_features = []
        for field_name, meta in zip(FIELD_ORDER, self.metadata.get("features", [])):
            ui_features.append(
                {
                    "field": field_name,
                    "label": meta["name"],
                    "min": meta["min"],
                    "max": meta["max"],
                    "mean": meta["mean"],
                    "median": meta["median"],
                }
            )
        return ui_features

    def get_samples_for_ui(self) -> List[Dict[str, Any]]:
        """Возвращает 5 контрольных примеров из теста с привязкой к именам полей формы."""
        feature_order = self.metadata.get("feature_order", [])
        samples = []
        for sample in self.metadata.get("test_samples", []):
            raw_feats = sample.get("features", {})
            mapped_feats = {
                field_name: raw_feats.get(col_name)
                for field_name, col_name in zip(FIELD_ORDER, feature_order)
            }
            samples.append(
                {
                    "sample_id": sample["sample_id"],
                    "features": mapped_feats,
                    "actual_modulus": sample.get("actual_modulus"),
                    "actual_strength": sample.get("actual_strength"),
                    "expected_modulus_prediction": sample.get("expected_modulus_prediction"),
                    "expected_strength_prediction": sample.get("expected_strength_prediction"),
                }
            )
        return samples

    def predict(self, payload: CompositeInput) -> PredictionResponse:
        if not self.is_loaded:
            raise RuntimeError("Модели не загружены. Вызовите load() при старте сервиса.")

        values = [getattr(payload, field) for field in FIELD_ORDER]
        X_input = np.array([values], dtype=float)

        # Проверка выхода параметров за границы обучающей выборки
        warnings: List[str] = []
        for val, meta in zip(values, self.metadata.get("features", [])):
            if val < meta["min"] or val > meta["max"]:
                warnings.append(
                    f"Параметр «{meta['name']}» ({val}) выходит за границы обучающей выборки "
                    f"[{meta['min']}; {meta['max']}]."
                )

        pred_modulus = float(self.modulus_model.predict(X_input)[0])
        pred_strength = float(self.strength_model.predict(X_input)[0])

        return PredictionResponse(
            tensile_modulus=round(pred_modulus, 4),
            tensile_strength=round(pred_strength, 4),
            models=self.metadata.get("models", {}),
            warnings=warnings,
        )


ml_service = CompositeMLService(artifacts_dir=Path(__file__).resolve().parent.parent / "artifacts")
