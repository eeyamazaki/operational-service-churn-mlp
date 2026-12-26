"""Preditor de cancelamento com decisão operacional e explicabilidade SHAP individual."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import CAT_COLS, FEATURE_COLS, NUM_COLS, PRAZO_MAP

_DEFAULT_HISTORY: dict[str, float | int] = {
    "hist_n_ordens": 0,
    "hist_n_cancelamentos": 0.0,
    "hist_taxa_cancelamento": 0.0,
    "hist_recencia_dias": -1.0,
    "hist_reincidencia_90d": 0,
}


@dataclass(frozen=True)
class OperationalDecisionPolicy:
    """Regra operacional que converte risco calibrado + contexto em ação."""

    high_risk_threshold: float = 0.45
    monitor_threshold: float = 0.25
    high_priority_codes: tuple[str, ...] = ("22",)
    reincidencia_escalation: int = 2

    def decide(
        self,
        probability: float,
        priori: str,
        hist_reincidencia_90d: int,
    ) -> tuple[str, str]:
        """Retorna ``(decisao, justificativa)`` para uma ordem na abertura."""
        if probability >= self.high_risk_threshold:
            return (
                "ACIONAR_FISCAL",
                f"Probabilidade calibrada ({probability:.2%}) acima do limiar de alto risco "
                f"({self.high_risk_threshold:.0%}).",
            )
        if probability >= self.monitor_threshold and priori in self.high_priority_codes:
            return (
                "ACIONAR_FISCAL",
                f"Risco moderado ({probability:.2%}) combinado com prioridade crítica ({priori}).",
            )
        if probability >= self.monitor_threshold and (
            hist_reincidencia_90d >= self.reincidencia_escalation
        ):
            return (
                "ACIONAR_FISCAL",
                f"Risco moderado ({probability:.2%}) combinado com reincidência em 90 dias "
                f"({hist_reincidencia_90d} ordens).",
            )
        if probability >= self.monitor_threshold:
            return (
                "MONITORAR",
                f"Probabilidade calibrada ({probability:.2%}) na faixa de atenção "
                f"({self.monitor_threshold:.0%}–{self.high_risk_threshold:.0%}).",
            )
        return (
            "NORMAL",
            f"Probabilidade calibrada ({probability:.2%}) abaixo do limiar de atenção "
            f"({self.monitor_threshold:.0%}).",
        )


def _prepare_order_frame(orders: list[dict[str, Any]]) -> pd.DataFrame:
    """Transforma payloads de abertura de ordem em DataFrame pronto para o pipeline."""
    rows: list[dict[str, Any]] = []
    for order in orders:
        cod_servico = str(order["COD_SERVICO_ETAPA"])
        if cod_servico not in PRAZO_MAP:
            raise ValueError(f"Código de serviço fora do escopo contratual: {cod_servico}")

        data_reg = pd.Timestamp(order["DATA_REG"])
        priori_str = str(order["PRIORI"])
        hora = int(data_reg.hour)
        dow = int(data_reg.dayofweek)

        rows.append(
            {
                "GRUPO_SERVICO_OPERACIONAL": str(order["GRUPO_SERVICO_OPERACIONAL"]),
                "COD_AREA_SERVICO": str(order["COD_AREA_SERVICO"]),
                "COD_SERVICO_ETAPA": cod_servico,
                "prazo_horas": int(PRAZO_MAP[cod_servico]),
                "priori_num": int(priori_str),
                "hora_abertura": hora,
                "dia_semana_num": dow,
                "mes": int(data_reg.month),
                "fim_de_semana": int(dow >= 5),
                "fora_horario_com": int(hora < 8 or hora >= 18),
                "hist_n_ordens": int(order.get("hist_n_ordens", _DEFAULT_HISTORY["hist_n_ordens"])),
                "hist_n_cancelamentos": float(
                    order.get("hist_n_cancelamentos", _DEFAULT_HISTORY["hist_n_cancelamentos"])
                ),
                "hist_taxa_cancelamento": float(
                    order.get("hist_taxa_cancelamento", _DEFAULT_HISTORY["hist_taxa_cancelamento"])
                ),
                "hist_recencia_dias": float(
                    order.get("hist_recencia_dias", _DEFAULT_HISTORY["hist_recencia_dias"])
                ),
                "hist_reincidencia_90d": int(
                    order.get("hist_reincidencia_90d", _DEFAULT_HISTORY["hist_reincidencia_90d"])
                ),
            }
        )
    return pd.DataFrame(rows, columns=FEATURE_COLS)


class ServiceCancellationPredictor:
    """Executa inferência calibrada, política operacional e explicação SHAP local."""

    def __init__(
        self,
        calibrated_pipeline: Any,
        raw_pipeline: Any,
        policy: OperationalDecisionPolicy | None = None,
        model_version: str = "xgboost_calibrated",
    ) -> None:
        self.calibrated_pipeline = calibrated_pipeline
        self.raw_pipeline = raw_pipeline
        self.policy = policy or OperationalDecisionPolicy()
        self.model_version = model_version
        self._feature_names = CAT_COLS + NUM_COLS
        self._explainer = shap.TreeExplainer(raw_pipeline.named_steps["clf"])

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Path,
    ) -> ServiceCancellationPredictor:
        """Carrega pipelines e threshold ótimo a partir do diretório de artefatos."""
        raw_path = artifacts_dir / "xgboost_pipeline.joblib"
        cal_path = artifacts_dir / "calibrated_pipeline.joblib"
        metrics_path = artifacts_dir / "metrics.json"

        raw_pipeline = joblib.load(raw_path)
        cal_pipeline = joblib.load(cal_path) if cal_path.exists() else raw_pipeline

        high_risk_thr = 0.45
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            opt = metrics.get("cost_optimal_threshold", {})
            if "threshold" in opt:
                high_risk_thr = float(opt["threshold"])

        monitor_thr = round(max(0.05, high_risk_thr * 0.6), 2)
        policy = OperationalDecisionPolicy(
            high_risk_threshold=high_risk_thr,
            monitor_threshold=monitor_thr,
        )
        return cls(
            calibrated_pipeline=cal_pipeline,
            raw_pipeline=raw_pipeline,
            policy=policy,
        )

    def _compute_top_shap_drivers(
        self,
        X_frame: pd.DataFrame,
        row_index: int = 0,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        transformed = self.raw_pipeline.named_steps["pre"].transform(X_frame)
        shap_vals = self._explainer.shap_values(transformed)
        if isinstance(shap_vals, list):
            row_shap = np.asarray(shap_vals[-1][row_index], dtype=float)
        else:
            row_shap = np.asarray(shap_vals[row_index], dtype=float)

        order = np.argsort(np.abs(row_shap))[::-1][:top_k]
        drivers: list[dict[str, Any]] = []
        for idx in order:
            impact = float(row_shap[idx])
            feature_name = self._feature_names[idx]
            drivers.append(
                {
                    "feature": feature_name,
                    "feature_value": X_frame.iloc[row_index][feature_name].item()
                    if hasattr(X_frame.iloc[row_index][feature_name], "item")
                    else str(X_frame.iloc[row_index][feature_name]),
                    "shap_impact": round(impact, 4),
                    "direction": "aumenta_risco" if impact >= 0 else "reduz_risco",
                }
            )
        return drivers

    def predict_one(self, order: dict[str, Any], top_k_drivers: int = 3) -> dict[str, Any]:
        """Prediz probabilidade calibrada, decisão operacional e top-k motivos SHAP."""
        X_frame = _prepare_order_frame([order])
        probability = float(self.calibrated_pipeline.predict_proba(X_frame)[0, 1])
        decision, reason = self.policy.decide(
            probability=probability,
            priori=str(order["PRIORI"]),
            hist_reincidencia_90d=int(order.get("hist_reincidencia_90d", 0)),
        )
        drivers = self._compute_top_shap_drivers(X_frame, row_index=0, top_k=top_k_drivers)
        return {
            "cancellation_probability": round(probability, 4),
            "decision": decision,
            "decision_reason": reason,
            "high_risk_threshold": self.policy.high_risk_threshold,
            "model_version": self.model_version,
            "top_drivers": drivers,
        }

    def predict_batch(
        self,
        orders: list[dict[str, Any]],
        include_shap: bool = False,
        top_k_drivers: int = 3,
    ) -> list[dict[str, Any]]:
        """Escora um lote de ordens de serviço com política operacional."""
        if not orders:
            return []

        X_frame = _prepare_order_frame(orders)
        probs = self.calibrated_pipeline.predict_proba(X_frame)[:, 1]
        results: list[dict[str, Any]] = []

        for i, order in enumerate(orders):
            probability = float(probs[i])
            decision, reason = self.policy.decide(
                probability=probability,
                priori=str(order["PRIORI"]),
                hist_reincidencia_90d=int(order.get("hist_reincidencia_90d", 0)),
            )
            drivers = (
                self._compute_top_shap_drivers(X_frame, row_index=i, top_k=top_k_drivers)
                if include_shap
                else []
            )
            results.append(
                {
                    "cancellation_probability": round(probability, 4),
                    "decision": decision,
                    "decision_reason": reason,
                    "high_risk_threshold": self.policy.high_risk_threshold,
                    "model_version": self.model_version,
                    "top_drivers": drivers,
                }
            )
        return results
