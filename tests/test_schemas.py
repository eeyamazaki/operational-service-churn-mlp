"""Testes unitários para contratos de dados Pandera."""

from __future__ import annotations

import pandera.pandas as pa
import pytest
from src.data.preprocessing import clean_and_filter
from src.data.schemas import validate_cleaned_orders, validate_feature_dataset
from src.data.synthetic import generate_synthetic_orders
from src.features.build_features import build_feature_dataset


def test_cleaned_orders_schema_accepts_valid_synthetic_data() -> None:
    cleaned = clean_and_filter(generate_synthetic_orders(n_orders=120, seed=1))
    validated = validate_cleaned_orders(cleaned)
    assert len(validated) == len(cleaned)


def test_cleaned_orders_schema_rejects_out_of_scope_polo() -> None:
    cleaned = clean_and_filter(generate_synthetic_orders(n_orders=120, seed=2))
    bad = cleaned.copy()
    bad.loc[0, "COD_POLO"] = "99"
    with pytest.raises(pa.errors.SchemaError):
        validate_cleaned_orders(bad)


def test_feature_dataset_schema_accepts_valid_features() -> None:
    cleaned = clean_and_filter(generate_synthetic_orders(n_orders=120, seed=3))
    features = build_feature_dataset(cleaned)
    validated = validate_feature_dataset(features)
    assert list(validated.columns) == list(features.columns)


def test_feature_dataset_schema_rejects_out_of_range_and_leakage() -> None:
    cleaned = clean_and_filter(generate_synthetic_orders(n_orders=120, seed=4))
    features = build_feature_dataset(cleaned)

    bad_rate = features.copy()
    bad_rate.loc[0, "hist_taxa_cancelamento"] = 1.5
    with pytest.raises(pa.errors.SchemaError):
        validate_feature_dataset(bad_rate)

    bad_recency = features.copy()
    bad_recency.loc[0, "hist_recencia_dias"] = -5.0
    with pytest.raises(pa.errors.SchemaError):
        validate_feature_dataset(bad_recency)

    with_leakage = features.copy()
    with_leakage["DATA_FIM_SERVICO"] = with_leakage["DATA_REG"]
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        validate_feature_dataset(with_leakage)
