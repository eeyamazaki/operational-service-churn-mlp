"""Treinamento, validação temporal, calibração, custo operacional e MLflow opcional."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from xgboost import XGBClassifier

from src.config import (
    CAT_COLS,
    FEATURE_COLS,
    NUM_COLS,
    RANDOM_STATE,
    TARGET_COL,
    TEMPORAL_SPLIT_DATE,
)
from src.models.calibration import (
    compute_calibration_metrics,
    fit_calibrated_model,
    select_cost_optimal_threshold,
)
from src.models.mlp import train_mlp


def _sklearn_version_tuple() -> tuple[int, int]:
    parts = sklearn.__version__.split(".")
    return (int(parts[0]), int(parts[1]))


def _make_target_encoder() -> TargetEncoder:
    """Instancia ``TargetEncoder`` sem ``FutureWarning`` no sklearn >= 1.9."""
    if _sklearn_version_tuple() >= (1, 9):
        return TargetEncoder(
            target_type="binary",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        )
    return TargetEncoder(target_type="binary", random_state=RANDOM_STATE)


def make_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Cria preprocessador com ``TargetEncoder`` nas categóricas (sem leakage no CV)."""
    numeric_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("te", _make_target_encoder(), CAT_COLS),
            ("num", numeric_transformer, NUM_COLS),
        ]
    )


def temporal_train_test_split(
    df: pd.DataFrame,
    cutoff: str = TEMPORAL_SPLIT_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Divide o dataset cronologicamente por ``DATA_REG``."""
    cutoff_ts = pd.Timestamp(cutoff)
    data_reg = pd.to_datetime(df["DATA_REG"])
    mask_train = data_reg < cutoff_ts
    mask_test = data_reg >= cutoff_ts

    if not mask_train.any() or not mask_test.any():
        raise ValueError(
            f"Split temporal inválido para cutoff={cutoff}: "
            f"treino={int(mask_train.sum())}, teste={int(mask_test.sum())}"
        )

    X_train = df.loc[mask_train, FEATURE_COLS].copy()
    X_test = df.loc[mask_test, FEATURE_COLS].copy()
    y_train = df.loc[mask_train, TARGET_COL].astype(int).copy()
    y_test = df.loc[mask_test, TARGET_COL].astype(int).copy()
    return X_train, X_test, y_train, y_test


def build_candidate_models(y_train: pd.Series) -> dict[str, Any]:
    """Instancia os modelos candidatos comparados no benchmark."""
    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = int((y_train == 0).sum())
    scale_pos = n_neg / n_pos

    return {
        "dummy": DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE),
        "logistic_regression": Pipeline(
            [
                ("pre", make_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("pre", make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            [
                ("pre", make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos,
                        random_state=RANDOM_STATE,
                        verbosity=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "xgboost": Pipeline(
            [
                ("pre", make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=scale_pos,
                        random_state=RANDOM_STATE,
                        eval_metric="aucpr",
                        verbosity=0,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate_temporal_cv(
    model: Any,
    df_train: pd.DataFrame,
    cv: int = 5,
) -> dict[str, float]:
    """Avalia um estimador com ``TimeSeriesSplit`` (janela expansiva cronológica)."""
    ordered = df_train.sort_values("DATA_REG", kind="mergesort").reset_index(drop=True)
    X_ord = ordered[FEATURE_COLS]
    y_ord = ordered[TARGET_COL].astype(int).to_numpy()

    tscv = TimeSeriesSplit(n_splits=cv)
    fold_aucs: list[float] = []
    fold_aps: list[float] = []

    for train_idx, val_idx in tscv.split(X_ord):
        y_tr_fold = y_ord[train_idx]
        y_va_fold = y_ord[val_idx]
        if len(np.unique(y_tr_fold)) < 2 or len(np.unique(y_va_fold)) < 2:
            continue

        fold_model = sklearn.base.clone(model)
        fold_model.fit(X_ord.iloc[train_idx], y_tr_fold)
        probs = fold_model.predict_proba(X_ord.iloc[val_idx])[:, 1]
        fold_aucs.append(float(roc_auc_score(y_va_fold, probs)))
        fold_aps.append(float(average_precision_score(y_va_fold, probs)))

    if not fold_aucs:
        return {
            "auc_roc_mean": 0.5,
            "auc_roc_std": 0.0,
            "avg_precision_mean": 0.0,
            "avg_precision_std": 0.0,
        }

    return {
        "auc_roc_mean": float(np.mean(fold_aucs)),
        "auc_roc_std": float(np.std(fold_aucs)),
        "avg_precision_mean": float(np.mean(fold_aps)),
        "avg_precision_std": float(np.std(fold_aps)),
    }


def evaluate_cv(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = 5,
) -> dict[str, float]:
    """Avalia um estimador com ``StratifiedKFold`` (mantido para comparação com notebooks)."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=skf,
        scoring=["roc_auc", "average_precision"],
        return_train_score=False,
        n_jobs=-1,
    )
    return {
        "auc_roc_mean": float(scores["test_roc_auc"].mean()),
        "auc_roc_std": float(scores["test_roc_auc"].std()),
        "avg_precision_mean": float(scores["test_average_precision"].mean()),
        "avg_precision_std": float(scores["test_average_precision"].std()),
    }


def evaluate_thresholds(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Calcula métricas operacionais (precision, recall, F1, alertas) por threshold."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    grid = thresholds if thresholds is not None else np.arange(0.10, 0.90, 0.05)

    rows = []
    for thr in grid:
        y_pred = (probs >= thr).astype(int)
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "precision": float(precision_score(y_t, y_pred, zero_division=0)),
                "recall": float(recall_score(y_t, y_pred, zero_division=0)),
                "f1": float(f1_score(y_t, y_pred, zero_division=0)),
                "n_alertas": int(y_pred.sum()),
                "tp": int(((y_pred == 1) & (y_t == 1)).sum()),
                "fp": int(((y_pred == 1) & (y_t == 0)).sum()),
                "fn": int(((y_pred == 0) & (y_t == 1)).sum()),
            }
        )
    return pd.DataFrame(rows)


def _build_reference_stats(
    df_train: pd.DataFrame,
    ref_probs: np.ndarray,
    decision_threshold: float,
) -> dict[str, Any]:
    """Exporta estatísticas resumidas de referência para monitoramento de drift."""
    numeric_summary: dict[str, dict[str, float]] = {}
    for col in NUM_COLS:
        values = df_train[col].astype(float)
        numeric_summary[col] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "p10": float(values.quantile(0.10)),
            "p50": float(values.quantile(0.50)),
            "p90": float(values.quantile(0.90)),
        }
    return {
        "n_reference": int(len(df_train)),
        "decision_threshold": float(decision_threshold),
        "reference_alert_rate": float((ref_probs >= decision_threshold).mean()),
        "numeric_features": numeric_summary,
    }


def _log_to_mlflow(
    summary: dict[str, Any],
    output_dir: Path,
    calibration_method: str,
    cost_fp: float,
    cost_fn: float,
) -> None:
    """Registra experimento opcionalmente no MLflow (importação lazy)."""
    import mlflow

    mlflow.set_experiment("operational-service-cancellation")
    with mlflow.start_run(run_name="xgboost_temporal_calibrated"):
        mlflow.log_params(
            {
                "n_train": summary["n_train"],
                "n_test": summary["n_test"],
                "calibration_method": calibration_method,
                "cost_fp": cost_fp,
                "cost_fn": cost_fn,
                "optimal_threshold": summary["cost_optimal_threshold"]["threshold"],
            }
        )
        xgb_cal = summary["test_metrics"]["xgboost_calibrated"]
        xgb_raw = summary["test_metrics"]["xgboost_raw"]
        mlflow.log_metrics(
            {
                "test_auc_roc_raw": xgb_raw["auc_roc"],
                "test_ap_raw": xgb_raw["avg_precision"],
                "test_brier_raw": xgb_raw["brier_score"],
                "test_ece_raw": xgb_raw["ece"],
                "test_auc_roc_calibrated": xgb_cal["auc_roc"],
                "test_ap_calibrated": xgb_cal["avg_precision"],
                "test_brier_calibrated": xgb_cal["brier_score"],
                "test_ece_calibrated": xgb_cal["ece"],
                "optimal_expected_cost": summary["cost_optimal_threshold"]["expected_cost"],
            }
        )
        mlflow.log_artifacts(str(output_dir))


def run_training_pipeline(
    features_path: Path,
    output_dir: Path,
    cv: int = 5,
    include_mlp: bool = False,
    calibration_method: str = "isotonic",
    cost_fp: float = 1.0,
    cost_fn: float = 4.0,
    use_mlflow: bool = False,
) -> dict[str, Any]:
    """Executa CV temporal, calibração, avaliação de custo e exporta artefatos."""
    df = pd.read_parquet(features_path)
    df_ordered = df.sort_values("DATA_REG", kind="mergesort").reset_index(drop=True)
    cutoff_ts = pd.Timestamp(TEMPORAL_SPLIT_DATE)
    df_train = df_ordered[pd.to_datetime(df_ordered["DATA_REG"]) < cutoff_ts].copy()
    X_train, X_test, y_train, y_test = temporal_train_test_split(df_ordered)

    models = build_candidate_models(y_train)
    temporal_cv_metrics: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        temporal_cv_metrics[name] = evaluate_temporal_cv(model, df_train, cv=cv)

    raw_champion, calibrated_champion, cal_report = fit_calibrated_model(
        models["xgboost"],
        X_train,
        y_train,
        method=calibration_method,
    )

    y_prob_raw_test = raw_champion.predict_proba(X_test)[:, 1]
    y_prob_cal_test = calibrated_champion.predict_proba(X_test)[:, 1]
    y_prob_cal_train = calibrated_champion.predict_proba(X_train)[:, 1]

    raw_cal_metrics = compute_calibration_metrics(y_test, y_prob_raw_test)
    cal_cal_metrics = compute_calibration_metrics(y_test, y_prob_cal_test)

    cost_optimal = select_cost_optimal_threshold(
        y_test,
        y_prob_cal_test,
        cost_fp=cost_fp,
        cost_fn=cost_fn,
    )

    test_metrics: dict[str, Any] = {
        "xgboost_raw": {
            "auc_roc": float(roc_auc_score(y_test, y_prob_raw_test)),
            "avg_precision": float(average_precision_score(y_test, y_prob_raw_test)),
            **raw_cal_metrics,
        },
        "xgboost_calibrated": {
            "auc_roc": float(roc_auc_score(y_test, y_prob_cal_test)),
            "avg_precision": float(average_precision_score(y_test, y_prob_cal_test)),
            **cal_cal_metrics,
        },
    }

    if include_mlp:
        pre = make_preprocessor(scale_numeric=True)
        X_tr_proc = pre.fit_transform(X_train, y_train).astype(np.float32)
        X_te_proc = pre.transform(X_test).astype(np.float32)
        mlp_res = train_mlp(
            X_tr_proc,
            y_train.to_numpy(dtype=np.float32),
            X_te_proc,
            y_test.to_numpy(dtype=np.float32),
            hidden_dims=[256, 128, 64, 32],
        )
        test_metrics["mlp_pytorch"] = {
            "auc_roc": mlp_res["auc_roc"],
            "avg_precision": mlp_res["avg_prec"],
            "epochs": mlp_res["epochs"],
        }

    thresholds_df = evaluate_thresholds(y_test, y_prob_cal_test)
    ref_stats = _build_reference_stats(
        df_train=df_train,
        ref_probs=y_prob_cal_train,
        decision_threshold=float(cost_optimal["threshold"]),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(raw_champion, output_dir / "xgboost_pipeline.joblib")
    joblib.dump(calibrated_champion, output_dir / "calibrated_pipeline.joblib")
    thresholds_df.to_csv(output_dir / "thresholds.csv", index=False)
    (output_dir / "reference_stats.json").write_text(
        json.dumps(ref_stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_cancel_rate": float(y_train.mean()),
        "test_cancel_rate": float(y_test.mean()),
        "temporal_cv_metrics": temporal_cv_metrics,
        "calibration_report": cal_report,
        "cost_optimal_threshold": cost_optimal,
        "test_metrics": test_metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if use_mlflow:
        _log_to_mlflow(summary, output_dir, calibration_method, cost_fp, cost_fn)

    return summary


def main() -> None:
    """CLI para treinamento, calibração e avaliação do pipeline."""
    parser = argparse.ArgumentParser(description="Treina e avalia modelos de cancelamento.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/features_modelo.parquet"),
        help="Parquet de features.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/model_artifacts"),
        help="Diretório de saída para métricas e modelos.",
    )
    parser.add_argument("--cv", type=int, default=5, help="Número de splits do TimeSeriesSplit.")
    parser.add_argument(
        "--calibration-method",
        choices=("isotonic", "sigmoid"),
        default="isotonic",
        help="Método de calibração pós-treino.",
    )
    parser.add_argument("--cost-fp", type=float, default=1.0, help="Custo relativo de FP.")
    parser.add_argument("--cost-fn", type=float, default=4.0, help="Custo relativo de FN.")
    parser.add_argument(
        "--include-mlp",
        action="store_true",
        help="Também treina e avalia a MLP PyTorch no split de teste.",
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Registra parâmetros, métricas e artefatos no MLflow.",
    )
    args = parser.parse_args()

    summary = run_training_pipeline(
        features_path=args.input,
        output_dir=args.output_dir,
        cv=args.cv,
        include_mlp=args.include_mlp,
        calibration_method=args.calibration_method,
        cost_fp=args.cost_fp,
        cost_fn=args.cost_fn,
        use_mlflow=args.mlflow,
    )
    cal = summary["test_metrics"]["xgboost_calibrated"]
    thr = summary["cost_optimal_threshold"]
    print(
        f"Treinamento concluído | XGBoost calibrado teste: AUC-ROC={cal['auc_roc']:.4f}, "
        f"AP={cal['avg_precision']:.4f}, Brier={cal['brier_score']:.4f}, ECE={cal['ece']:.4f} | "
        f"threshold ótimo={thr['threshold']:.2f} | artefatos em {args.output_dir}"
    )


if __name__ == "__main__":
    main()
