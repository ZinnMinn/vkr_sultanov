from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.ml_service import MatrixFillerMLService
from app.schemas import CompositeInput, PredictionResponse

BASE_DIR = Path(__file__).resolve().parent.parent
ml_service = MatrixFillerMLService(artifacts_dir=BASE_DIR / "artifacts")


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_service.load()
    yield


app = FastAPI(
    title="Прогнозирование соотношения «матрица–наполнитель»",
    description="Веб-сервис рекомендации соотношения матрица–наполнитель композиционных материалов на базе ИНС.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": ml_service.is_loaded,
        "target_name": ml_service.target_name,
    }


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict_api(payload: CompositeInput) -> PredictionResponse:
    return ml_service.predict(payload)


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "features": ml_service.metadata.get("features", []),
            "test_samples": ml_service.get_test_samples(),
            "form_values": {},
            "prediction": None,
            "error": None,
        },
    )


@app.post("/predict-form", response_class=HTMLResponse)
async def predict_form(request: Request) -> HTMLResponse:
    raw_form = await request.form()
    form_values = {str(k): str(v) for k, v in raw_form.items()}

    try:
        numeric_data = {k: float(v.replace(",", ".")) for k, v in form_values.items()}
        payload = CompositeInput(**numeric_data)
        prediction = ml_service.predict(payload)
        error = None
    except (ValueError, ValidationError) as exc:
        prediction = None
        error = f"Ошибка валидации входных данных: {exc}"

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "features": ml_service.metadata.get("features", []),
            "test_samples": ml_service.get_test_samples(),
            "form_values": form_values,
            "prediction": prediction,
            "error": error,
        },
    )
