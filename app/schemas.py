from typing import Dict, List
from pydantic import BaseModel, Field, field_validator


class CompositeInput(BaseModel):
    """11 допустимых входных параметров композита (без утечки целевых свойств)."""

    matrix_filler_ratio: float = Field(
        ..., ge=0, description="Соотношение матрица-наполнитель"
    )
    density: float = Field(
        ..., gt=0, description="Плотность, кг/м3"
    )
    elastic_modulus: float = Field(
        ..., ge=0, description="Модуль упругости, ГПа"
    )
    hardener_amount: float = Field(
        ..., ge=0, description="Количество отвердителя, м.%"
    )
    epoxy_groups: float = Field(
        ..., ge=0, description="Содержание эпоксидных групп, %_2"
    )
    flash_point: float = Field(
        ..., ge=0, description="Температура вспышки, С_2"
    )
    surface_density: float = Field(
        ..., ge=0, description="Поверхностная плотность, г/м2"
    )
    resin_consumption: float = Field(
        ..., ge=0, description="Потребление смолы, г/м2"
    )
    stitch_angle: float = Field(
        ..., description="Угол нашивки, град (только 0 или 90)"
    )
    stitch_step: float = Field(
        ..., ge=0, description="Шаг нашивки"
    )
    stitch_density: float = Field(
        ..., ge=0, description="Плотность нашивки"
    )

    @field_validator("stitch_angle")
    @classmethod
    def validate_stitch_angle(cls, v: float) -> float:
        if v not in (0, 90):
            raise ValueError("Угол нашивки может принимать только значения 0 или 90 градусов")
        return float(v)


class PredictionResponse(BaseModel):
    """Результат прогнозирования механических свойств композита."""

    tensile_modulus: float = Field(
        ..., description="Прогноз: Модуль упругости при растяжении, ГПа"
    )
    tensile_strength: float = Field(
        ..., description="Прогноз: Прочность при растяжении, МПа"
    )
    models: Dict[str, str] = Field(
        default_factory=dict, description="Использованные модели"
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Предупреждения о выходе параметров за границы обучающей выборки",
    )
