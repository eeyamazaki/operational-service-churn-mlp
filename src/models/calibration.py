"""Calibração de probabilidades, métricas Brier/ECE e seleção de threshold por custo."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score


def compute_calibration_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Calcula Brier Score e Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=float)
    probs = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)

    brier = float(brier_score_loss(y_t, probs))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_t)
    if n_total > 0:
        for i in range(n_bins):
            low, high = bin_edges[i], bin_edges[i + 1]
            mask = (probs >= low) & (probs <= high if i == n_bins - 1 else probs < high)
            if not np.any(mask):
                continue
            bin_acc = float(y_t[mask].mean())
            bin_conf = float(probs[mask].mean())
            ece += (float(mask.sum()) / n_total) * abs(bin_acc - bin_conf)

    return {"brier_score": brier, "ece": float(ece)}


def fit_calibrated_model(
    base_estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    method: str = "isotonic",
    cal_fraction: float = 0.15,
) -> tuple[Any, Any, dict[str, Any]]:
    """Ajusta o modelo base e calibra probabilidades em fatia temporal final.

    Usa ``FrozenEstimator`` para compatibilidade com scikit-learn >= 1.6 (sem o
    argumento removido ``cv="prefit"``). Caso a fatia de calibração contenha
    apenas uma classe, retorna o modelo base sem calibração com aviso no relatório.
    """
    n_samples = len(X_train)
    split_idx = int(n_samples * (1.0 - cal_fraction))
    split_idx = max(1, min(split_idx, n_samples - 1))

    X_fit = X_train.iloc[:split_idx]
    y_fit = y_train.iloc[:split_idx] if isinstance(y_train, pd.Series) else y_train[:split_idx]
    X_cal = X_train.iloc[split_idx:]
    y_cal = y_train.iloc[split_idx:] if isinstance(y_train, pd.Series) else y_train[split_idx:]

    base_estimator.fit(X_fit, y_fit)
    raw_probs = base_estimator.predict_proba(X_cal)[:, 1]
    raw_metrics = compute_calibration_metrics(y_cal, raw_probs)

    if len(np.unique(y_cal)) < 2 or len(y_cal) < 20:
        return (
            base_estimator,
            base_estimator,
            {
                "method": "none",
                "applied": False,
                "n_cal_samples": int(len(y_cal)),
                "raw_brier": raw_metrics["brier_score"],
                "calibrated_brier": raw_metrics["brier_score"],
                "raw_ece": raw_metrics["ece"],
                "calibrated_ece": raw_metrics["ece"],
            },
        )

    calibrator = CalibratedClassifierCV(FrozenEstimator(base_estimator), method=method)
    calibrator.fit(X_cal, y_cal)
    cal_probs = calibrator.predict_proba(X_cal)[:, 1]
    cal_metrics = compute_calibration_metrics(y_cal, cal_probs)

    return (
        base_estimator,
        calibrator,
        {
            "method": method,
            "applied": True,
            "n_cal_samples": int(len(y_cal)),
            "raw_brier": raw_metrics["brier_score"],
            "calibrated_brier": cal_metrics["brier_score"],
            "raw_ece": raw_metrics["ece"],
            "calibrated_ece": cal_metrics["ece"],
        },
    )


def select_cost_optimal_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    cost_fp: float = 1.0,
    cost_fn: float = 4.0,
    thresholds: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Seleciona o threshold que minimiza ``cost_fp * FP + cost_fn * FN``."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    grid = thresholds if thresholds is not None else np.arange(0.10, 0.90, 0.05)

    best: dict[str, float | int] | None = None
    for thr in grid:
        y_pred = (probs >= thr).astype(int)
        tp = int(((y_pred == 1) & (y_t == 1)).sum())
        fp = int(((y_pred == 1) & (y_t == 0)).sum())
        fn = int(((y_pred == 0) & (y_t == 1)).sum())
        expected_cost = float(cost_fp * fp + cost_fn * fn)

        candidate: dict[str, float | int] = {
            "threshold": round(float(thr), 2),
            "expected_cost": expected_cost,
            "cost_fp": float(cost_fp),
            "cost_fn": float(cost_fn),
            "precision": float(precision_score(y_t, y_pred, zero_division=0)),
            "recall": float(recall_score(y_t, y_pred, zero_division=0)),
            "f1": float(f1_score(y_t, y_pred, zero_division=0)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
        if best is None or candidate["expected_cost"] < best["expected_cost"]:
            best = candidate

    assert best is not None
    return best
