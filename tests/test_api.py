"""Testes de integração da API FastAPI e da política operacional com SHAP local."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from src.data.preprocessing import clean_and_filter
from src.data.synthetic import generate_synthetic_orders
from src.features.build_features import build_feature_dataset
from src.inference.predictor import OperationalDecisionPolicy, ServiceCancellationPredictor
from src.models.calibration import fit_calibrated_model
from src.models.train import build_candidate_models, temporal_train_test_split


@pytest.fixture(scope="module")
def sample_predictor() -> ServiceCancellationPredictor:
    raw = generate_synthetic_orders(n_orders=600, seed=7)
    features = build_feature_dataset(clean_and_filter(raw))
    X_train, _, y_train, _ = temporal_train_test_split(features)
    base = build_candidate_models(y_train)["xgboost"]
    raw_model, cal_model, _ = fit_calibrated_model(base, X_train, y_train, method="sigmoid")
    return ServiceCancellationPredictor(
        calibrated_pipeline=cal_model,
        raw_pipeline=raw_model,
        policy=OperationalDecisionPolicy(high_risk_threshold=0.45, monitor_threshold=0.25),
    )


def _sample_order_payload() -> dict:
    return {
        "DATA_REG": "2020-02-15T20:30:00",
        "COD_SERVICO_ETAPA": "2.010",
        "PRIORI": "22",
        "GRUPO_SERVICO_OPERACIONAL": "3",
        "COD_AREA_SERVICO": "1301",
        "hist_n_ordens": 3,
        "hist_n_cancelamentos": 2.0,
        "hist_taxa_cancelamento": 0.67,
        "hist_recencia_dias": 12.0,
        "hist_reincidencia_90d": 2,
    }


def test_operational_policy_escalation_rules() -> None:
    policy = OperationalDecisionPolicy(high_risk_threshold=0.45, monitor_threshold=0.25)

    assert policy.decide(0.60, "10", 0)[0] == "ACIONAR_FISCAL"
    assert policy.decide(0.30, "22", 0)[0] == "ACIONAR_FISCAL"
    assert policy.decide(0.30, "10", 2)[0] == "ACIONAR_FISCAL"
    assert policy.decide(0.30, "10", 0)[0] == "MONITORAR"
    assert policy.decide(0.10, "22", 3)[0] == "NORMAL"


def test_api_degraded_when_model_not_loaded() -> None:
    app.state.predictor = None
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["model_loaded"] is False

    pred = client.post("/predict", json=_sample_order_payload())
    assert pred.status_code == 503


def test_api_predict_and_batch_with_shap_drivers(
    sample_predictor: ServiceCancellationPredictor,
) -> None:
    app.state.predictor = sample_predictor
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_loaded"] is True

    pred = client.post("/predict", json=_sample_order_payload())
    assert pred.status_code == 200
    body = pred.json()
    assert 0.0 <= body["cancellation_probability"] <= 1.0
    assert body["decision"] in ("ACIONAR_FISCAL", "MONITORAR", "NORMAL")
    assert len(body["top_drivers"]) == 3

    batch = client.post(
        "/predict/batch",
        json={"orders": [_sample_order_payload(), _sample_order_payload()], "include_shap": False},
    )
    assert batch.status_code == 200
    batch_body = batch.json()
    assert batch_body["n_orders"] == 2
    assert len(batch_body["predictions"]) == 2


def test_api_rejects_invalid_service_code(
    sample_predictor: ServiceCancellationPredictor,
) -> None:
    app.state.predictor = sample_predictor
    client = TestClient(app)

    bad_payload = _sample_order_payload()
    bad_payload["COD_SERVICO_ETAPA"] = "9.999"
    res = client.post("/predict", json=bad_payload)
    assert res.status_code == 422
