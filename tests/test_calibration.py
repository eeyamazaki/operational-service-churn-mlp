"""Testes unitários para calibração de probabilidades e seleção de threshold por custo."""

from __future__ import annotations

import numpy as np
import pytest
from src.data.preprocessing import clean_and_filter
from src.data.synthetic import generate_synthetic_orders
from src.features.build_features import build_feature_dataset
from src.models.calibration import (
    compute_calibration_metrics,
    fit_calibrated_model,
    select_cost_optimal_threshold,
)
from src.models.train import build_candidate_models, temporal_train_test_split


def test_compute_calibration_metrics_perfect_vs_poor() -> None:
    y_true = np.array([0, 0, 1, 1])
    perfect = compute_calibration_metrics(y_true, np.array([0.0, 0.0, 1.0, 1.0]))
    poor = compute_calibration_metrics(y_true, np.array([0.9, 0.9, 0.1, 0.1]))

    assert perfect["brier_score"] == pytest.approx(0.0)
    assert perfect["ece"] == pytest.approx(0.0)
    assert poor["brier_score"] > 0.7
    assert poor["ece"] > 0.7


def test_fit_calibrated_model_returns_valid_probabilities() -> None:
    raw = generate_synthetic_orders(n_orders=700, seed=11)
    features = build_feature_dataset(clean_and_filter(raw))
    X_train, X_test, y_train, _ = temporal_train_test_split(features)

    base = build_candidate_models(y_train)["xgboost"]
    raw_model, cal_model, report = fit_calibrated_model(base, X_train, y_train, method="sigmoid")

    probs = cal_model.predict_proba(X_test)[:, 1]
    assert raw_model is not None
    assert report["applied"] is True
    assert report["method"] == "sigmoid"
    assert probs.shape == (len(X_test),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_select_cost_optimal_threshold_lowers_threshold_when_fn_is_costly() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.10, 0.22, 0.35, 0.55, 0.32, 0.45, 0.65, 0.85])

    balanced = select_cost_optimal_threshold(y_true, y_prob, cost_fp=1.0, cost_fn=1.0)
    high_fn = select_cost_optimal_threshold(y_true, y_prob, cost_fp=1.0, cost_fn=8.0)

    assert high_fn["threshold"] <= balanced["threshold"]
    assert high_fn["recall"] >= balanced["recall"]
