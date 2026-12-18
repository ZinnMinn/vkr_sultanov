from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from tensorflow import keras

from app.schemas import CompositeInput, PredictionResponse, RangeWarning


class MatrixFillerMLService:
    def __init__(self, artifacts_dir: str | Path = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.model_path = self.artifacts_dir / "matrix_filler_nn.keras"
        self.scaler_path = self.artifacts_dir / "matrix_filler_scaler.joblib"
        self.metadata_path = self.artifacts_dir / "feature_metadata.json"

        self.model: keras.Model | None = None
        self.scaler: Any = None
        self.metadata: dict[str, Any] = {}
        self.feature_order: list[str] = []
        self.feature_bounds: dict[str, tuple[float, float]] = {}
        self.target_name: str = "Соотношение матрица-наполнитель"

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.scaler is not None and len(self.feature_order) == 12

    def load(self) -> None:
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Не найден файл метаданных: {self.metadata_path}")
        if not self.scaler_path.exists():
            raise FileNotFoundError(f"Не найден файл скейлера: {self.scaler_path}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Не найден файл модели: {self.model_path}")

        with self.metadata_path.open("r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.target_name = str(self.metadata.get("target_name", self.target_name))
        self.feature_order = list(self.metadata["feature_order"])

        self.feature_bounds.clear()
        for item in self.metadata.get("features", []):
            self.feature_bounds[item["name"]] = (float(item["min"]), float(item["max"]))

        self.scaler = joblib.load(self.scaler_path)
        self.model = keras.models.load_model(self.model_path)

    def _collect_range_warnings(self, ordered_values: dict[str, float]) -> list[RangeWarning]:
        warnings_list: list[RangeWarning] = []
        for col, val in ordered_values.items():
            if col not in self.feature_bounds:
                continue
            low, high = self.feature_bounds[col]
            if val < low:
                warnings_list.append(
                    RangeWarning(feature=col, value=val, train_min=low, train_max=high, direction="below_min")
                )
            elif val > high:
                warnings_list.append(
                    RangeWarning(feature=col, value=val, train_min=low, train_max=high, direction="above_max")
                )
        return warnings_list

    def predict(self, payload: CompositeInput) -> PredictionResponse:
        if not self.is_loaded:
            self.load()

        ordered = payload.to_ordered_dict(self.feature_order)
        vector = np.array([[ordered[col] for col in self.feature_order]], dtype=np.float32)

        scaled_vector = self.scaler.transform(vector)
        raw_pred = self.model.predict(scaled_vector, verbose=0)
        ratio = float(np.asarray(raw_pred).reshape(-1)[0])

        return PredictionResponse(
            target_name=self.target_name,
            matrix_filler_ratio=round(ratio, 6),
            model_artifact=self.model_path.name,
            warnings=self._collect_range_warnings(ordered),
        )

    def get_test_samples(self) -> list[dict[str, Any]]:
        return list(self.metadata.get("test_samples", []))
