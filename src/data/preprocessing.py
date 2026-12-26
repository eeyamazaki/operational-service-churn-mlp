"""Pipeline de carregamento, limpeza e filtragem de negócio das ordens de serviço."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import (
    DATE_COLS,
    LIST_CODS,
    POLOS_ALVO,
    REQUIRED_NON_NULL_COLS,
    STR_COLS,
    TARGET_COL,
)
from src.data.schemas import INVALID_LIGACAO_ID, validate_cleaned_orders


def load_raw_data(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """Carrega CSV bruto preservando zeros à esquerda em colunas de código."""
    return pd.read_csv(path, dtype=dict.fromkeys(STR_COLS, str), nrows=nrows)


def clean_and_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica parse de datas, limpeza básica, regras de escopo e criação do target."""
    out = df.copy()

    for col in DATE_COLS:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], errors="coerce")

    out = out[out["ID_LIGACAO"].notna() & (out["ID_LIGACAO"] != INVALID_LIGACAO_ID)]
    out = out[out["DATA_INICIO_SERVICO"].notna()]

    if "OBSERVACAO" in out.columns:
        out = out.drop(columns=["OBSERVACAO"])

    out = out[out["COD_POLO"].isin(POLOS_ALVO)]
    out = out[out["COD_SERVICO_ETAPA"].isin(LIST_CODS)]

    present_required = [col for col in REQUIRED_NON_NULL_COLS if col in out.columns]
    out = out.dropna(subset=present_required)

    out = out.copy()
    out[TARGET_COL] = out["COD_SERVICO_EXECUTADO"].astype(str).str.startswith("3").astype(int)
    out = out.reset_index(drop=True)
    if len(out) > 0:
        out = validate_cleaned_orders(out)
    return out


def main() -> None:
    """CLI para limpeza e filtragem dos dados brutos."""
    parser = argparse.ArgumentParser(description="Limpa e filtra ordens de serviço brutas.")
    parser.add_argument("--input", type=Path, required=True, help="Caminho do CSV bruto.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/servicos_limpos.parquet"),
        help="Caminho do Parquet de saída.",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Limite opcional de linhas para leitura.",
    )
    args = parser.parse_args()

    raw = load_raw_data(args.input, nrows=args.nrows)
    cleaned = clean_and_filter(raw)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(args.output, index=False)
    print(
        f"Limpeza concluída: {len(raw):,} -> {len(cleaned):,} ordens "
        f"(taxa de cancelamento={cleaned[TARGET_COL].mean():.2%}) salvo em {args.output}"
    )


if __name__ == "__main__":
    main()
