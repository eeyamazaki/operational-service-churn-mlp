"""Construção do dataset de features no nível de ordem de serviço (anti-leakage)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURE_COLS, FORBIDDEN_LEAKAGE_COLS, PRAZO_MAP, TARGET_COL
from src.data.schemas import validate_feature_dataset

REINCIDENCIA_WINDOW_DAYS = 90


def add_service_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona prazo contratual (horas) e prioridade numérica."""
    out = df.copy()
    out["prazo_horas"] = out["COD_SERVICO_ETAPA"].map(PRAZO_MAP)
    out["priori_num"] = pd.to_numeric(out["PRIORI"], errors="coerce")
    return out


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extrai features temporais conhecidas no instante de abertura (DATA_REG)."""
    out = df.copy()
    data_reg = pd.to_datetime(out["DATA_REG"], errors="coerce")
    out["DATA_REG"] = data_reg
    out["hora_abertura"] = data_reg.dt.hour
    out["dia_semana_num"] = data_reg.dt.dayofweek
    out["mes"] = data_reg.dt.month
    out["fim_de_semana"] = (out["dia_semana_num"] >= 5).astype(int)
    out["fora_horario_com"] = ((out["hora_abertura"] < 8) | (out["hora_abertura"] >= 18)).astype(
        int
    )
    return out


def compute_reincidencia_90d(df: pd.DataFrame) -> pd.Series:
    """Conta ordens anteriores do mesmo grupo operacional nos 90 dias prévios.

    Implementação vetorizada em O(N log N) com ``np.searchsorted`` que replica
    exatamente a regra estrita ``t - 90 dias <= t_prev < t`` (sem leakage para
    ordens no mesmo timestamp ou futuras).
    """
    window_ns = np.int64(pd.Timedelta(days=REINCIDENCIA_WINDOW_DAYS).value)
    counts = np.zeros(len(df), dtype=np.int64)

    ts_ns = pd.to_datetime(df["DATA_REG"]).astype("datetime64[ns]").astype("int64").to_numpy()
    pos_map = pd.RangeIndex(len(df))
    temp = pd.DataFrame(
        {
            "ID_LIGACAO": df["ID_LIGACAO"].to_numpy(),
            "GRUPO_SERVICO_OPERACIONAL": df["GRUPO_SERVICO_OPERACIONAL"].to_numpy(),
            "ts_ns": ts_ns,
            "pos": pos_map.to_numpy(),
        }
    )

    for _, group in temp.groupby(["ID_LIGACAO", "GRUPO_SERVICO_OPERACIONAL"], sort=False):
        if len(group) <= 1:
            continue
        order = np.argsort(group["ts_ns"].to_numpy(), kind="mergesort")
        g_ts = group["ts_ns"].to_numpy()[order]
        g_pos = group["pos"].to_numpy()[order]

        left = np.searchsorted(g_ts, g_ts - window_ns, side="left")
        right = np.searchsorted(g_ts, g_ts, side="left")
        counts[g_pos] = right - left

    return pd.Series(counts, index=df.index, name="hist_reincidencia_90d", dtype="int64")


def add_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona estatísticas históricas por ligação usando apenas ordens anteriores."""
    out = df.sort_values(["ID_LIGACAO", "DATA_REG"], kind="mergesort").reset_index(drop=True)

    grp_target = out.groupby("ID_LIGACAO")[TARGET_COL]
    out["hist_n_ordens"] = out.groupby("ID_LIGACAO").cumcount()
    out["hist_n_cancelamentos"] = grp_target.transform(
        lambda s: s.shift(1).expanding().sum()
    ).fillna(0.0)
    out["hist_taxa_cancelamento"] = grp_target.transform(
        lambda s: s.shift(1).expanding().mean()
    ).fillna(0.0)

    data_anterior = out.groupby("ID_LIGACAO")["DATA_REG"].shift(1)
    out["hist_recencia_dias"] = (
        (out["DATA_REG"] - data_anterior).dt.total_seconds() / 86400.0
    ).fillna(-1.0)
    out["hist_reincidencia_90d"] = compute_reincidencia_90d(out)

    return out


def validate_no_leakage(df: pd.DataFrame) -> None:
    """Garante que nenhuma coluna proibida (pós-execução) esteja presente no dataset."""
    leaked = [col for col in FORBIDDEN_LEAKAGE_COLS if col in df.columns]
    if leaked:
        raise ValueError(f"Data leakage detectado! Colunas proibidas presentes: {leaked}")


def build_feature_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Executa todo o pipeline de engenharia de features e valida ausência de leakage/nulos."""
    out = add_service_features(df)
    out = add_temporal_features(out)
    out = add_historical_features(out)

    selected_cols = ["DATA_REG", *FEATURE_COLS, TARGET_COL]
    df_model = out[selected_cols].copy()

    validate_no_leakage(df_model)
    null_count = int(df_model.isna().sum().sum())
    if null_count > 0:
        null_cols = df_model.isna().sum()
        null_cols = null_cols[null_cols > 0].to_dict()
        raise ValueError(f"Valores nulos inesperados nas features ({null_count}): {null_cols}")

    if len(df_model) > 0:
        df_model = validate_feature_dataset(df_model)

    return df_model


def main() -> None:
    """CLI para geração do Parquet final de features."""
    parser = argparse.ArgumentParser(description="Constrói dataset de features para modelagem.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/servicos_limpos.parquet"),
        help="Parquet de entrada (saída de preprocessing.py).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/features_modelo.parquet"),
        help="Parquet final de features.",
    )
    args = parser.parse_args()

    cleaned = pd.read_parquet(args.input)
    features_df = build_feature_dataset(cleaned)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(args.output, index=False)
    print(
        f"Features salvas em {args.output}: {features_df.shape[0]:,} linhas x "
        f"{features_df.shape[1]} colunas"
    )


if __name__ == "__main__":
    main()
