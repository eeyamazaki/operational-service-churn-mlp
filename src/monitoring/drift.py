"""Cálculo de Population Stability Index (PSI) e gate de drift entre safras."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import NUM_COLS


def compute_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Calcula PSI usando faixas quantílicas definidas na distribuição de referência."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]

    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        # Feature constante na referência: compara proporção diferente do valor constante
        const_val = edges[0]
        changed_ratio = float(np.mean(act != const_val))
        return 0.0 if changed_ratio == 0.0 else float(changed_ratio * np.log((changed_ratio) / eps))

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(exp_counts.sum(), 1), eps, 1.0)
    act_pct = np.clip(act_counts / max(act_counts.sum(), 1), eps, 1.0)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi)


def classify_psi(
    psi: float,
    warn_threshold: float = 0.10,
    alert_threshold: float = 0.25,
) -> str:
    """Classifica severidade do drift conforme faixas clássicas de PSI."""
    if psi >= alert_threshold:
        return "ALERT"
    if psi >= warn_threshold:
        return "WARN"
    return "OK"


def evaluate_batch_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    reference_probs: np.ndarray | None = None,
    current_probs: np.ndarray | None = None,
    features: list[str] | None = None,
    decision_threshold: float = 0.45,
) -> dict[str, Any]:
    """Avalia drift em features numéricas e opcionalmente no score/taxa de alertas."""
    target_features = (
        features
        if features is not None
        else [c for c in NUM_COLS if c in reference_df.columns and c in current_df.columns]
    )
    severity_rank = {"OK": 0, "WARN": 1, "ALERT": 2}

    feature_reports: dict[str, dict[str, float | str]] = {}
    overall = "OK"

    for col in target_features:
        psi = compute_psi(reference_df[col].to_numpy(), current_df[col].to_numpy())
        status = classify_psi(psi)
        feature_reports[col] = {"psi": round(psi, 4), "status": status}
        if severity_rank[status] > severity_rank[overall]:
            overall = status

    score_report: dict[str, float | str] | None = None
    if reference_probs is not None and current_probs is not None:
        score_psi = compute_psi(reference_probs, current_probs)
        score_status = classify_psi(score_psi)
        ref_rate = float(np.mean(np.asarray(reference_probs) >= decision_threshold))
        cur_rate = float(np.mean(np.asarray(current_probs) >= decision_threshold))
        score_report = {
            "psi": round(score_psi, 4),
            "status": score_status,
            "reference_alert_rate": round(ref_rate, 4),
            "current_alert_rate": round(cur_rate, 4),
            "alert_rate_delta": round(cur_rate - ref_rate, 4),
        }
        if severity_rank[score_status] > severity_rank[overall]:
            overall = score_status

    return {
        "gate_status": overall,
        "n_reference": int(len(reference_df)),
        "n_current": int(len(current_df)),
        "features": feature_reports,
        "score_drift": score_report,
    }


def main() -> None:
    """CLI para avaliação de drift entre duas safras Parquet."""
    parser = argparse.ArgumentParser(description="Calcula relatório de drift (PSI) entre safras.")
    parser.add_argument("--reference", type=Path, required=True, help="Parquet de referência.")
    parser.add_argument("--current", type=Path, required=True, help="Parquet da safra atual.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/drift_report.json"),
        help="Arquivo JSON de saída.",
    )
    args = parser.parse_args()

    ref_df = pd.read_parquet(args.reference)
    cur_df = pd.read_parquet(args.current)
    report = evaluate_batch_drift(ref_df, cur_df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Relatório de drift salvo em {args.output} | gate_status={report['gate_status']}")


if __name__ == "__main__":
    main()
