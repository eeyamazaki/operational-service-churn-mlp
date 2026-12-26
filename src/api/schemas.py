"""Schemas Pydantic v2 para validação dos endpoints FastAPI."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.config import LIST_CODS


class OrderPredictionRequest(BaseModel):
    """Payload de abertura de ordem de serviço (sem campos pós-execução)."""

    DATA_REG: datetime = Field(..., description="Timestamp ISO-8601 de abertura da ordem.")
    COD_SERVICO_ETAPA: str = Field(..., description="Código contratual do serviço solicitado.")
    PRIORI: str = Field(..., description="Código de prioridade da ordem (ex.: '10', '21', '22').")
    GRUPO_SERVICO_OPERACIONAL: str = Field(..., description="Grupo operacional do serviço.")
    COD_AREA_SERVICO: str = Field(..., description="Código geográfico da área de serviço.")
    hist_n_ordens: int = Field(0, ge=0, description="Ordens anteriores da ligação.")
    hist_n_cancelamentos: float = Field(
        0.0, ge=0.0, description="Cancelamentos anteriores da ligação."
    )
    hist_taxa_cancelamento: float = Field(
        0.0, ge=0.0, le=1.0, description="Taxa histórica de cancelamento da ligação."
    )
    hist_recencia_dias: float = Field(
        -1.0, ge=-1.0, description="Dias desde a ordem anterior (-1 se primeira ordem)."
    )
    hist_reincidencia_90d: int = Field(
        0, ge=0, description="Ordens do mesmo grupo nos 90 dias anteriores."
    )

    @field_validator("COD_SERVICO_ETAPA")
    @classmethod
    def validate_service_code(cls, value: str) -> str:
        if value not in LIST_CODS:
            raise ValueError(f"COD_SERVICO_ETAPA '{value}' fora dos 65 códigos contratuais.")
        return value


class ShapDriver(BaseModel):
    """Contribuição SHAP individual de uma feature para a predição."""

    feature: str
    feature_value: str | int | float
    shap_impact: float
    direction: Literal["aumenta_risco", "reduz_risco"]


class OrderPredictionResponse(BaseModel):
    """Resultado da inferência calibrada e decisão operacional."""

    cancellation_probability: float = Field(..., ge=0.0, le=1.0)
    decision: Literal["ACIONAR_FISCAL", "MONITORAR", "NORMAL"]
    decision_reason: str
    high_risk_threshold: float
    model_version: str
    top_drivers: list[ShapDriver] = Field(default_factory=list)


class BatchPredictionRequest(BaseModel):
    """Requisição de escoragem em lote (1 a 500 ordens)."""

    orders: list[OrderPredictionRequest] = Field(..., min_length=1, max_length=500)
    include_shap: bool = False


class BatchPredictionResponse(BaseModel):
    """Resposta consolidada de escoragem em lote."""

    n_orders: int
    n_acionar_fiscal: int
    predictions: list[OrderPredictionResponse]


class HealthResponse(BaseModel):
    """Status operacional da API e carregamento do modelo."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    high_risk_threshold: float | None = None
