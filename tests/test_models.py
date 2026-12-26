"""Testes unitários e integração ponta a ponta para modelagem, CV temporal e MLP PyTorch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from src.config import TARGET_COL, TEMPORAL_SPLIT_DATE
from src.data.preprocessing import clean_and_filter
from src.data.synthetic import generate_synthetic_orders
from src.features.build_features import build_feature_dataset
from src.models.mlp import TabularMLP, count_trainable_params, train_mlp
from src.models.train import (
    build_candidate_models,
    evaluate_temporal_cv,
    evaluate_thresholds,
    make_preprocessor,
    run_training_pipeline,
    temporal_train_test_split,
)


def test_tabular_mlp_shape_and_param_count() -> None:
    model = TabularMLP(input_dim=15, hidden_dims=[64, 32], dropout=0.3)
    assert count_trainable_params(model) == 3329

    model.eval()
    batch = torch.randn(16, 15)
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (16,)


def test_evaluate_thresholds_columns_and_counts() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.6, 0.9])
    df_thr = evaluate_thresholds(y_true, y_prob, thresholds=np.array([0.5]))

    row = df_thr.iloc[0]
    assert row["threshold"] == 0.5
    assert row["tp"] == 2
    assert row["fp"] == 0
    assert row["fn"] == 0
    assert row["precision"] == 1.0
    assert row["recall"] == 1.0
    assert row["f1"] == 1.0


def test_candidate_models_include_lightgbm_and_temporal_cv_runs() -> None:
    raw = generate_synthetic_orders(n_orders=500, seed=42)
    features_df = build_feature_dataset(clean_and_filter(raw))
    df_train = features_df[
        pd.to_datetime(features_df["DATA_REG"]) < pd.Timestamp(TEMPORAL_SPLIT_DATE)
    ]
    models = build_candidate_models(df_train[TARGET_COL])

    assert "lightgbm" in models
    assert "xgboost" in models
    cv_res = evaluate_temporal_cv(models["logistic_regression"], df_train, cv=3)
    assert 0.0 <= cv_res["auc_roc_mean"] <= 1.0
    assert 0.0 <= cv_res["avg_precision_mean"] <= 1.0


def test_end_to_end_synthetic_pipeline_xgb_and_mlp() -> None:
    raw = generate_synthetic_orders(n_orders=600, seed=42)
    cleaned = clean_and_filter(raw)
    features_df = build_feature_dataset(cleaned)

    X_train, X_test, y_train, y_test = temporal_train_test_split(features_df)
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert pd.to_datetime(features_df.loc[X_train.index, "DATA_REG"]).max() < pd.Timestamp(
        TEMPORAL_SPLIT_DATE
    )
    assert pd.to_datetime(features_df.loc[X_test.index, "DATA_REG"]).min() >= pd.Timestamp(
        TEMPORAL_SPLIT_DATE
    )

    xgb_pipeline = build_candidate_models(y_train)["xgboost"]
    xgb_pipeline.fit(X_train, y_train)
    probs = xgb_pipeline.predict_proba(X_test)[:, 1]
    assert probs.shape == (len(X_test),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    pre = make_preprocessor(scale_numeric=True)
    X_tr_proc = pre.fit_transform(X_train, y_train).astype(np.float32)
    X_te_proc = pre.transform(X_test).astype(np.float32)
    mlp_res = train_mlp(
        X_tr_proc,
        y_train.to_numpy(dtype=np.float32),
        X_te_proc,
        y_test.to_numpy(dtype=np.float32),
        hidden_dims=[32, 16],
        batch_size=64,
        max_epochs=3,
        patience=3,
        device=torch.device("cpu"),
    )
    assert mlp_res["epochs"] <= 3
    assert 0.0 <= mlp_res["auc_roc"] <= 1.0


def test_run_training_pipeline_exports_all_artifacts(tmp_path: Path) -> None:
    raw = generate_synthetic_orders(n_orders=650, seed=19)
    features_df = build_feature_dataset(clean_and_filter(raw))
    features_path = tmp_path / "features.parquet"
    features_df.to_parquet(features_path, index=False)

    out_dir = tmp_path / "artifacts"
    summary = run_training_pipeline(
        features_path=features_path,
        output_dir=out_dir,
        cv=3,
        calibration_method="sigmoid",
    )

    assert (out_dir / "xgboost_pipeline.joblib").exists()
    assert (out_dir / "calibrated_pipeline.joblib").exists()
    assert (out_dir / "thresholds.csv").exists()
    assert (out_dir / "reference_stats.json").exists()
    assert (out_dir / "metrics.json").exists()

    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "temporal_cv_metrics" in saved
    assert "xgboost_calibrated" in saved["test_metrics"]
    assert "lightgbm" in summary["temporal_cv_metrics"]
