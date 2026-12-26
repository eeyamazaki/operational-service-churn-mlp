"""Treinamento, validação temporal, avaliação por threshold e persistência do modelo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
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
from sklearn.model_selection import StratifiedKFold, cross_validate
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
    """Instancia os modelos candidatos comparados no estudo."""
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


def evaluate_cv(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = 5,
) -> dict[str, float]:
    """Avalia um estimador com ``StratifiedKFold`` em AUC-ROC e Average Precision."""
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


def run_training_pipeline(
    features_path: Path,
    output_dir: Path,
    cv: int = 5,
    include_mlp: bool = False,
) -> dict[str, Any]:
    """Executa avaliação CV, treino do campeão XGBoost e exporta artefatos."""
    df = pd.read_parquet(features_path)
    X_train, X_test, y_train, y_test = temporal_train_test_split(df)

    models = build_candidate_models(y_train)
    cv_metrics: dict[str, dict[str, float]] = {}
    for name, model in models.items():
        cv_metrics[name] = evaluate_cv(model, X_train, y_train, cv=cv)

    champion = models["xgboost"]
    champion.fit(X_train, y_train)
    y_prob_test = champion.predict_proba(X_test)[:, 1]

    test_metrics: dict[str, Any] = {
        "xgboost": {
            "auc_roc": float(roc_auc_score(y_test, y_prob_test)),
            "avg_precision": float(average_precision_score(y_test, y_prob_test)),
        }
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

    thresholds_df = evaluate_thresholds(y_test, y_prob_test)

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion, output_dir / "xgboost_pipeline.joblib")
    thresholds_df.to_csv(output_dir / "thresholds.csv", index=False)

    summary = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_cancel_rate": float(y_train.mean()),
        "test_cancel_rate": float(y_test.mean()),
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """CLI para treinamento e avaliação do pipeline."""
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
        help="Diretório de saída para métricas e modelo.",
    )
    parser.add_argument("--cv", type=int, default=5, help="Número de folds do StratifiedKFold.")
    parser.add_argument(
        "--include-mlp",
        action="store_true",
        help="Também treina e avalia a MLP PyTorch no split de teste.",
    )
    args = parser.parse_args()

    summary = run_training_pipeline(
        features_path=args.input,
        output_dir=args.output_dir,
        cv=args.cv,
        include_mlp=args.include_mlp,
    )
    xgb_test = summary["test_metrics"]["xgboost"]
    print(
        f"Treinamento concluído | XGBoost teste: AUC-ROC={xgb_test['auc_roc']:.4f}, "
        f"AP={xgb_test['avg_precision']:.4f} | artefatos em {args.output_dir}"
    )


if __name__ == "__main__":
    main()
