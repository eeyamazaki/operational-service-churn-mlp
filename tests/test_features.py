"""Testes unitários para engenharia de features e prevenção de data leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from src.config import FEATURE_COLS, FORBIDDEN_LEAKAGE_COLS, LIST_CODS, PRAZO_MAP, TARGET_COL
from src.features.build_features import (
    add_historical_features,
    add_temporal_features,
    build_feature_dataset,
    compute_reincidencia_90d,
    validate_no_leakage,
)


def _brute_force_reincidencia_90d(df: pd.DataFrame) -> list[int]:
    """Referência literal equivalente ao loop original do notebook."""
    out = []
    window = pd.Timedelta(days=90)
    for _, row in df.iterrows():
        mask = (
            (df["ID_LIGACAO"] == row["ID_LIGACAO"])
            & (df["GRUPO_SERVICO_OPERACIONAL"] == row["GRUPO_SERVICO_OPERACIONAL"])
            & (df["DATA_REG"] < row["DATA_REG"])
            & (df["DATA_REG"] >= row["DATA_REG"] - window)
        )
        out.append(int(mask.sum()))
    return out


def test_prazo_map_contains_all_65_contract_codes() -> None:
    assert len(PRAZO_MAP) == 65
    assert len(set(LIST_CODS)) == 65
    assert PRAZO_MAP["1.010"] == 24
    assert PRAZO_MAP["1.601"] == 48
    assert PRAZO_MAP["2.080"] == 72
    assert PRAZO_MAP["1.555"] == 96
    assert PRAZO_MAP["1.040"] == 120
    assert PRAZO_MAP["1.200"] == 168
    assert PRAZO_MAP["1.044"] == 240


def test_temporal_features_weekend_and_off_hours() -> None:
    df = pd.DataFrame(
        {
            "DATA_REG": pd.to_datetime(
                [
                    "2020-01-06 10:00:00",  # segunda, comercial
                    "2020-01-11 07:59:00",  # sábado, fora do comercial
                    "2020-01-12 18:00:00",  # domingo, fora do comercial
                ]
            )
        }
    )
    out = add_temporal_features(df)

    assert out["fim_de_semana"].tolist() == [0, 1, 1]
    assert out["fora_horario_com"].tolist() == [0, 1, 1]
    assert out["dia_semana_num"].tolist() == [0, 5, 6]


def test_historical_features_are_strictly_anti_leakage() -> None:
    df = pd.DataFrame(
        {
            "ID_LIGACAO": ["L1", "L1", "L1", "L2"],
            "GRUPO_SERVICO_OPERACIONAL": ["3", "3", "3", "7"],
            "DATA_REG": pd.to_datetime(
                [
                    "2019-01-01 09:00:00",
                    "2019-01-11 09:00:00",
                    "2019-04-01 09:00:00",  # exatamente 90 dias após 01/01
                    "2019-01-05 09:00:00",
                ]
            ),
            TARGET_COL: [1, 0, 1, 1],
        }
    )
    out = add_historical_features(df)
    l1 = out[out["ID_LIGACAO"] == "L1"].reset_index(drop=True)

    assert l1["hist_n_ordens"].tolist() == [0, 1, 2]
    assert l1["hist_n_cancelamentos"].tolist() == [0.0, 1.0, 1.0]
    assert np.allclose(l1["hist_taxa_cancelamento"].tolist(), [0.0, 1.0, 0.5])
    assert np.allclose(l1["hist_recencia_dias"].tolist(), [-1.0, 10.0, 80.0])


def test_compute_reincidencia_90d_matches_reference_including_ties_and_boundaries() -> None:
    df = pd.DataFrame(
        {
            "ID_LIGACAO": ["A", "A", "A", "A", "A", "A"],
            "GRUPO_SERVICO_OPERACIONAL": ["3", "3", "3", "3", "3", "7"],
            "DATA_REG": pd.to_datetime(
                [
                    "2019-01-01 10:00:00",
                    "2019-01-01 10:00:00",  # empate de timestamp não conta
                    "2019-01-15 10:00:00",
                    "2019-04-01 10:00:00",  # exatamente 90 dias após 01/01
                    "2019-04-01 10:00:01",  # 1s além dos 90 dias de 01/01
                    "2019-01-16 10:00:00",  # grupo diferente
                ]
            ),
        }
    )
    expected = _brute_force_reincidencia_90d(df)
    actual = compute_reincidencia_90d(df).tolist()
    assert actual == expected


def test_validate_no_leakage_raises_for_forbidden_columns() -> None:
    for col in FORBIDDEN_LEAKAGE_COLS:
        bad_df = pd.DataFrame({col: [1], TARGET_COL: [0]})
        with pytest.raises(ValueError, match="leakage"):
            validate_no_leakage(bad_df)


def test_build_feature_dataset_output_columns_and_zero_nulls() -> None:
    df = pd.DataFrame(
        {
            "ID_LIGACAO": ["001", "001"],
            "GRUPO_SERVICO_OPERACIONAL": ["3", "3"],
            "COD_AREA_SERVICO": ["0701", "0701"],
            "COD_SERVICO_ETAPA": ["2.010", "2.010"],
            "COD_SERVICO_EXECUTADO": ["3.010", "2.010"],
            "PRIORI": ["22", "10"],
            "DATA_REG": pd.to_datetime(["2019-05-01 08:30:00", "2019-05-10 19:15:00"]),
            "DATA_FIM_SERVICO": pd.to_datetime(["2019-05-02 08:30:00", "2019-05-11 19:15:00"]),
            TARGET_COL: [1, 0],
        }
    )
    result = build_feature_dataset(df)

    assert list(result.columns) == ["DATA_REG", *FEATURE_COLS, TARGET_COL]
    assert int(result.isna().sum().sum()) == 0
    validate_no_leakage(result)
