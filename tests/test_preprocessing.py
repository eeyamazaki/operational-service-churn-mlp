"""Testes unitários para limpeza, filtros de negócio e geração sintética."""

from __future__ import annotations

import pandas as pd
from src.config import LIST_CODS, POLOS_ALVO, TARGET_COL
from src.data.preprocessing import INVALID_LIGACAO_ID, clean_and_filter
from src.data.synthetic import generate_synthetic_orders


def _make_sample_raw() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "CODIGO": "1",
                "COD_POLO": "07",
                "COD_AREA_SERVICO": "0701",
                "COD_SETOR_ABAST": "A001B",
                "COD_BACIA_ESGOT": "E001",
                "COD_SERVICO_ETAPA": "1.020",
                "COD_SERVICO_EXECUTADO": "1.020",
                "ID_LIGACAO": "000000000000001",
                "GRUPO_SERVICO_OPERACIONAL": "7",
                "PRIORI": "10",
                "DATA_REG": "2019-06-01 10:00:00",
                "DATA_INICIO_SERVICO": "2019-06-01 11:00:00",
                "DATA_FIM_SERVICO": "2019-06-01 12:00:00",
                "OBSERVACAO": None,
            },
            {
                "CODIGO": "2",
                "COD_POLO": "13",
                "COD_AREA_SERVICO": "1301",
                "COD_SETOR_ABAST": "A002B",
                "COD_BACIA_ESGOT": "E002",
                "COD_SERVICO_ETAPA": "2.010",
                "COD_SERVICO_EXECUTADO": "3.010",
                "ID_LIGACAO": "000000000000002",
                "GRUPO_SERVICO_OPERACIONAL": "3",
                "PRIORI": "22",
                "DATA_REG": "2019-06-02 20:00:00",
                "DATA_INICIO_SERVICO": "2019-06-02 21:00:00",
                "DATA_FIM_SERVICO": "2019-06-02 22:00:00",
                "OBSERVACAO": None,
            },
            {
                "CODIGO": "3",
                "COD_POLO": "10",  # fora do escopo
                "COD_AREA_SERVICO": "1001",
                "COD_SETOR_ABAST": "A003B",
                "COD_BACIA_ESGOT": "E003",
                "COD_SERVICO_ETAPA": "1.020",
                "COD_SERVICO_EXECUTADO": "1.020",
                "ID_LIGACAO": "000000000000003",
                "GRUPO_SERVICO_OPERACIONAL": "7",
                "PRIORI": "10",
                "DATA_REG": "2019-06-03 10:00:00",
                "DATA_INICIO_SERVICO": "2019-06-03 11:00:00",
                "DATA_FIM_SERVICO": "2019-06-03 12:00:00",
                "OBSERVACAO": None,
            },
            {
                "CODIGO": "4",
                "COD_POLO": "12",
                "COD_AREA_SERVICO": "1290",
                "COD_SETOR_ABAST": "A004B",
                "COD_BACIA_ESGOT": "E004",
                "COD_SERVICO_ETAPA": "9.999",  # serviço fora do contrato
                "COD_SERVICO_EXECUTADO": "9.999",
                "ID_LIGACAO": "000000000000004",
                "GRUPO_SERVICO_OPERACIONAL": "7",
                "PRIORI": "10",
                "DATA_REG": "2019-06-04 10:00:00",
                "DATA_INICIO_SERVICO": "2019-06-04 11:00:00",
                "DATA_FIM_SERVICO": "2019-06-04 12:00:00",
                "OBSERVACAO": None,
            },
            {
                "CODIGO": "5",
                "COD_POLO": "12",
                "COD_AREA_SERVICO": "1290",
                "COD_SETOR_ABAST": "A005B",
                "COD_BACIA_ESGOT": "E005",
                "COD_SERVICO_ETAPA": "1.020",
                "COD_SERVICO_EXECUTADO": "1.020",
                "ID_LIGACAO": INVALID_LIGACAO_ID,  # ligação inválida
                "GRUPO_SERVICO_OPERACIONAL": "7",
                "PRIORI": "10",
                "DATA_REG": "2019-06-05 10:00:00",
                "DATA_INICIO_SERVICO": "2019-06-05 11:00:00",
                "DATA_FIM_SERVICO": "2019-06-05 12:00:00",
                "OBSERVACAO": None,
            },
            {
                "CODIGO": "6",
                "COD_POLO": "12",
                "COD_AREA_SERVICO": "1290",
                "COD_SETOR_ABAST": "A006B",
                "COD_BACIA_ESGOT": None,  # nulo em coluna obrigatória
                "COD_SERVICO_ETAPA": "1.020",
                "COD_SERVICO_EXECUTADO": "1.020",
                "ID_LIGACAO": "000000000000006",
                "GRUPO_SERVICO_OPERACIONAL": "7",
                "PRIORI": "10",
                "DATA_REG": "2019-06-06 10:00:00",
                "DATA_INICIO_SERVICO": "2019-06-06 11:00:00",
                "DATA_FIM_SERVICO": "2019-06-06 12:00:00",
                "OBSERVACAO": None,
            },
        ]
    )


def test_clean_and_filter_applies_business_rules_and_target() -> None:
    cleaned = clean_and_filter(_make_sample_raw())

    assert len(cleaned) == 2
    assert "OBSERVACAO" not in cleaned.columns
    assert set(cleaned["COD_POLO"]).issubset(POLOS_ALVO)
    assert set(cleaned["COD_SERVICO_ETAPA"]).issubset(LIST_CODS)
    assert cleaned[TARGET_COL].tolist() == [0, 1]


def test_generate_synthetic_orders_schema_and_cleaning() -> None:
    raw = generate_synthetic_orders(n_orders=400, seed=7)
    cleaned = clean_and_filter(raw)

    assert len(raw) == 400
    assert 250 <= len(cleaned) < 400
    assert cleaned[TARGET_COL].nunique() == 2
    cancel_rate = cleaned[TARGET_COL].mean()
    assert 0.15 <= cancel_rate <= 0.50
