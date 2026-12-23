from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.ml_service import ml_service
from app.schemas import CompositeInput, PredictionResponse

BASE_DIR = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_service.load()
    yield


app = FastAPI(
    title="Прогнозирование свойств композиционных материалов",
    description=(
        "Веб-сервис прогнозирования модуля упругости при растяжении (ГПа) "
        "и прочности при растяжении (МПа) по 11 входным параметрам композита."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


@app.get("/health")
def health_check():
    if not ml_service.is_loaded:
        raise HTTPException(status_code=503, detail="Модели не загружены")
    return {
        "status": "ok",
        "targets": ml_service.metadata.get("targets", []),
        "models": ml_service.metadata.get("models", {}),
        "n_features": ml_service.metadata.get("n_features", 11),
    }


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict_api(payload: CompositeInput):
    return ml_service.predict(payload)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "features": ml_service.get_features_for_ui(),
            "samples": ml_service.get_samples_for_ui(),
            "models": ml_service.metadata.get("models", {}),
            "form_values": {},
            "result": None,
            "error": None,
        },
    )


@app.post("/predict-form", response_class=HTMLResponse)
def predict_form(
    request: Request,
    matrix_filler_ratio: float = Form(...),
    density: float = Form(...),
    elastic_modulus: float = Form(...),
    hardener_amount: float = Form(...),
    epoxy_groups: float = Form(...),
    flash_point: float = Form(...),
    surface_density: float = Form(...),
    resin_consumption: float = Form(...),
    stitch_angle: float = Form(...),
    stitch_step: float = Form(...),
    stitch_density: float = Form(...),
):
    raw_values = {
        "matrix_filler_ratio": matrix_filler_ratio,
        "density": density,
        "elastic_modulus": elastic_modulus,
        "hardener_amount": hardener_amount,
        "epoxy_groups": epoxy_groups,
        "flash_point": flash_point,
        "surface_density": surface_density,
        "resin_consumption": resin_consumption,
        "stitch_angle": stitch_angle,
        "stitch_step": stitch_step,
        "stitch_density": stitch_density,
    }

    try:
        payload = CompositeInput(**raw_values)
        result = ml_service.predict(payload)
        error = None
    except ValidationError as exc:
        result = None
        error = f"Ошибка валидации входных данных: {exc.errors()[0]['msg']}"

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "features": ml_service.get_features_for_ui(),
            "samples": ml_service.get_samples_for_ui(),
            "models": ml_service.metadata.get("models", {}),
            "form_values": raw_values,
            "result": result,
            "error": error,
        },
    )
