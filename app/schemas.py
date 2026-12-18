from __future__ import annotations

import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class CompositeInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    density: float = Field(..., alias="Плотность, кг/м3", ge=0.0)
    elastic_modulus: float = Field(..., alias="модуль упругости, ГПа", ge=0.0)
    hardener_amount: float = Field(..., alias="Количество отвердителя, м.%", ge=0.0)
    epoxy_groups: float = Field(..., alias="Содержание эпоксидных групп,%_2", ge=0.0)
    flash_point: float = Field(..., alias="Температура вспышки, С_2", ge=0.0)
    surface_density: float = Field(..., alias="Поверхностная плотность, г/м2", ge=0.0)
    tensile_modulus: float = Field(..., alias="Модуль упругости при растяжении, ГПа", ge=0.0)
    tensile_strength: float = Field(..., alias="Прочность при растяжении, МПа", ge=0.0)
    resin_consumption: float = Field(..., alias="Потребление смолы, г/м2", ge=0.0)
    stitch_angle: float = Field(..., alias="Угол нашивки, град", ge=0.0, le=90.0)
    stitch_step: float = Field(..., alias="Шаг нашивки", ge=0.0)
    stitch_density: float = Field(..., alias="Плотность нашивки", ge=0.0)

    @field_validator("*")
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Значение должно быть конечным числом")
        return float(value)

    def to_ordered_dict(self, feature_order: list[str]) -> dict[str, float]:
        dumped = self.model_dump(by_alias=True)
        return {col: float(dumped[col]) for col in feature_order}


class RangeWarning(BaseModel):
    feature: str
    value: float
    train_min: float
    train_max: float
    direction: Literal["below_min", "above_max"]


class PredictionResponse(BaseModel):
    target_name: str
    matrix_filler_ratio: float
    model_artifact: str
    warnings: list[RangeWarning] = Field(default_factory=list)
