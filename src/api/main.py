"""Aplicação FastAPI para predição calibrada de cancelamento de ordens de serviço."""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, HTTPException, Request

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    OrderPredictionRequest,
    OrderPredictionResponse,
)
from src.inference.predictor import ServiceCancellationPredictor

logger = structlog.get_logger(__name__)


def _load_predictor_from_env() -> ServiceCancellationPredictor | None:
    artifacts_dir = Path(os.getenv("MODEL_ARTIFACTS_DIR", "reports/model_artifacts"))
    raw_path = artifacts_dir / "xgboost_pipeline.joblib"
    if not raw_path.exists():
        logger.warning("model_artifacts_not_found", artifacts_dir=str(artifacts_dir))
        return None
    predictor = ServiceCancellationPredictor.from_artifacts(artifacts_dir)
    logger.info(
        "model_loaded",
        artifacts_dir=str(artifacts_dir),
        high_risk_threshold=predictor.policy.high_risk_threshold,
    )
    return predictor


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carrega artefatos do modelo na inicialização da aplicação."""
    if not hasattr(app.state, "predictor"):
        app.state.predictor = _load_predictor_from_env()
    yield


app = FastAPI(
    title="Operational Service Cancellation API",
    description=(
        "API de predição calibrada de cancelamento de ordens de serviço na abertura, "
        "com política operacional de acionamento de fiscal e explicabilidade SHAP."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_request_latency(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "http_request",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=round(elapsed_ms, 2),
    )
    return response


def _get_predictor(request: Request) -> ServiceCancellationPredictor:
    predictor: ServiceCancellationPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo não carregado. Execute o pipeline de treino antes de consultar /predict.",
        )
    return predictor


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(request: Request) -> HealthResponse:
    """Verifica disponibilidade do serviço e status do modelo carregado."""
    predictor: ServiceCancellationPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        return HealthResponse(status="degraded", model_loaded=False)
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=predictor.model_version,
        high_risk_threshold=predictor.policy.high_risk_threshold,
    )


@app.post("/predict", response_model=OrderPredictionResponse, tags=["inference"])
def predict(payload: OrderPredictionRequest, request: Request) -> OrderPredictionResponse:
    """Escora uma ordem de serviço na abertura e retorna top-3 motivos SHAP."""
    predictor = _get_predictor(request)
    result = predictor.predict_one(payload.model_dump(), top_k_drivers=3)
    return OrderPredictionResponse(**result)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
def predict_batch(payload: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
    """Escora um lote de ordens de serviço com política operacional."""
    predictor = _get_predictor(request)
    orders = [item.model_dump() for item in payload.orders]
    results = predictor.predict_batch(orders, include_shap=payload.include_shap)
    predictions = [OrderPredictionResponse(**row) for row in results]
    n_fiscal = sum(1 for item in predictions if item.decision == "ACIONAR_FISCAL")
    return BatchPredictionResponse(
        n_orders=len(predictions),
        n_acionar_fiscal=n_fiscal,
        predictions=predictions,
    )
