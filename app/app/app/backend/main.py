from __future__ import annotations

import logging
import warnings
from contextlib import asynccontextmanager
from io import BytesIO
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

if __package__:
    from .config import ALLOWED_IMAGE_FORMATS, CORS_ORIGINS, MAX_IMAGE_BYTES, MODEL_CONFIG
    from .model_loader import ModelNotLoadedError, ModelRuntime, load_models
else:
    from config import ALLOWED_IMAGE_FORMATS, CORS_ORIGINS, MAX_IMAGE_BYTES, MODEL_CONFIG
    from model_loader import ModelNotLoadedError, ModelRuntime, load_models

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TopPredictionResponse(BaseModel):
    disease: str
    disease_id: str
    class_index: int = Field(ge=0)
    confidence: float = Field(ge=0, le=100)


class PredictionResponse(BaseModel):
    model: str
    disease: str | None
    disease_id: str | None
    confidence: float = Field(ge=0, le=100)
    confidence_threshold: float = Field(ge=0, le=100)
    latency_ms: int = Field(ge=0)
    status: Literal["complete", "review_required"]
    predicted_class_index: int = Field(ge=0)
    top_predictions: list[TopPredictionResponse]
    model_version: str
    class_mapping_verified: bool
    class_mapping_id: str


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.models = load_models()
    loaded_count = sum(runtime.loaded for runtime in application.state.models.values())
    logger.info("DermAI backend started; %s/%s models loaded.", loaded_count, len(MODEL_CONFIG))
    yield
    application.state.models.clear()


app = FastAPI(
    title="DermAI inference API",
    version="1.0.0",
    description="Local multi-model dermatology image inference service.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    models: dict[str, dict[str, Any]] = {
        model_id: runtime.health()
        for model_id, runtime in app.state.models.items()
    }
    all_loaded = bool(models) and all(model["loaded"] for model in models.values())
    return {
        "status": "online" if all_loaded else "degraded",
        "models": models,
        "notebook_paths": {
            model_id: model["notebook_path"]
            for model_id, model in MODEL_CONFIG.items()
        },
    }


@app.post("/api/predict/dinov2", response_model=PredictionResponse)
async def predict_dinov2(image: UploadFile = File(...)) -> dict[str, Any]:
    return await _predict("dinov2", image)


@app.post("/api/predict/dinov3", response_model=PredictionResponse)
async def predict_dinov3(image: UploadFile = File(...)) -> dict[str, Any]:
    return await _predict("dinov3", image)


@app.post("/api/predict/siglipv2", response_model=PredictionResponse)
async def predict_siglipv2(image: UploadFile = File(...)) -> dict[str, Any]:
    return await _predict("siglipv2", image)


async def _predict(model_id: str, upload: UploadFile) -> dict[str, Any]:
    runtime: ModelRuntime | None = app.state.models.get(model_id)
    if runtime is None or not runtime.loaded:
        detail = runtime.error if runtime else "Model is not configured."
        await upload.close()
        raise HTTPException(status_code=503, detail=detail)

    try:
        content = await _read_limited(upload)
    finally:
        await upload.close()

    try:
        image = await run_in_threadpool(_decode_image, content)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise HTTPException(
            status_code=400,
            detail="Upload must be a readable JPEG, PNG, or WebP image within the pixel limit.",
        ) from error

    try:
        return await run_in_threadpool(runtime.predict, image)
    except ModelNotLoadedError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("Inference failed for %s.", model_id)
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed for {runtime.name}.",
        ) from error


async def _read_limited(upload: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(64 * 1024):
        total += len(chunk)
        if total > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MB upload limit.",
            )
        chunks.append(chunk)
    if not chunks:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    return b"".join(chunks)


def _decode_image(content: bytes) -> Image.Image:
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(BytesIO(content)) as source:
            if source.format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Only JPEG, PNG, and WebP images are supported.",
                )
            source.load()
            return source.convert("RGB")


@app.exception_handler(HTTPException)
async def http_error_handler(request: Any, error: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=error.status_code,
        content={"detail": error.detail},
        headers=error.headers,
    )
