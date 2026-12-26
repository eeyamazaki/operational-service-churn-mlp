"""Contratos de dados com Pandera para entrada limpa e matriz de features."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from src.config import LIST_CODS, POLOS_ALVO

VALID_DEADLINES: tuple[int, ...] = (24, 48, 72, 96, 120, 168, 240)
INVALID_LIGACAO_ID = "000000000000000"

CLEANED_ORDERS_SCHEMA = pa.DataFrameSchema(
    columns={
        "COD_POLO": pa.Column(str, pa.Check.isin(POLOS_ALVO), nullable=False),
        "COD_SERVICO_ETAPA": pa.Column(str, pa.Check.isin(LIST_CODS), nullable=False),
        "ID_LIGACAO": pa.Column(
            str,
            pa.Check.not_equal_to(INVALID_LIGACAO_ID),
            nullable=False,
        ),
        "GRUPO_SERVICO_OPERACIONAL": pa.Column(str, nullable=False),
        "COD_AREA_SERVICO": pa.Column(str, nullable=False),
        "PRIORI": pa.Column(str, nullable=False),
        "DATA_REG": pa.Column(pa.DateTime, nullable=False),
        "cancelado": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    coerce=True,
    strict=False,
)

# strict=True garante que nenhuma coluna de leakage possa vazar para a modelagem
FEATURE_DATASET_SCHEMA = pa.DataFrameSchema(
    columns={
        "DATA_REG": pa.Column(pa.DateTime, nullable=False),
        "GRUPO_SERVICO_OPERACIONAL": pa.Column(str, nullable=False),
        "COD_AREA_SERVICO": pa.Column(str, nullable=False),
        "COD_SERVICO_ETAPA": pa.Column(str, pa.Check.isin(LIST_CODS), nullable=False),
        "prazo_horas": pa.Column(int, pa.Check.isin(VALID_DEADLINES), nullable=False),
        "priori_num": pa.Column(int, pa.Check.ge(0), nullable=False),
        "hora_abertura": pa.Column(int, pa.Check.in_range(0, 23), nullable=False),
        "dia_semana_num": pa.Column(int, pa.Check.in_range(0, 6), nullable=False),
        "mes": pa.Column(int, pa.Check.in_range(1, 12), nullable=False),
        "fim_de_semana": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "fora_horario_com": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
        "hist_n_ordens": pa.Column(int, pa.Check.ge(0), nullable=False),
        "hist_n_cancelamentos": pa.Column(float, pa.Check.ge(0.0), nullable=False),
        "hist_taxa_cancelamento": pa.Column(float, pa.Check.in_range(0.0, 1.0), nullable=False),
        "hist_recencia_dias": pa.Column(float, pa.Check.ge(-1.0), nullable=False),
        "hist_reincidencia_90d": pa.Column(int, pa.Check.ge(0), nullable=False),
        "cancelado": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    coerce=True,
    strict=True,
)


def validate_cleaned_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Valida contrato de dados das ordens filtradas antes da feature engineering."""
    return CLEANED_ORDERS_SCHEMA.validate(df)


def validate_feature_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Valida contrato estrito (schema + ranges + anti-leakage) do dataset de features."""
    return FEATURE_DATASET_SCHEMA.validate(df)
