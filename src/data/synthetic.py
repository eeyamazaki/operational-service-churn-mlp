"""Gerador de dados sintéticos anonimizados para reprodutibilidade do pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import LIST_CODS, POLOS_ALVO, PRAZO_MAP, RANDOM_STATE

_OUT_OF_SCOPE_POLOS = ("10", "22")
_GRUPOS_OP = ("1", "2", "3", "4", "5", "6", "7", "8", "10", "11")
_PRIORIDADES = ("10", "21", "22")
_PRIORIDADE_PROBS = (0.85, 0.05, 0.10)
_AREAS_POR_POLO = {
    "07": ("0701", "0702", "0704", "0705", "0708"),
    "12": ("1290", "1291", "1292", "1293", "1295"),
    "13": ("1301", "1302", "1303", "1304", "1305"),
    "10": ("1001",),
    "22": ("2201",),
}


def generate_synthetic_orders(n_orders: int = 3000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Gera ordens de serviço sintéticas com o mesmo schema dos dados reais.

    Inclui ligações recorrentes, variação sazonal/operacional realista (~30% de
    cancelamento) e uma pequena fração de registros fora de escopo/nulos para
    exercitar todas as regras de limpeza de ``clean_and_filter``.
    """
    rng = np.random.default_rng(seed)

    start_ts = pd.Timestamp("2018-04-01")
    end_ts = pd.Timestamp("2020-04-27")
    total_seconds = int((end_ts - start_ts).total_seconds())

    offsets = rng.integers(0, total_seconds, size=n_orders)
    data_reg = start_ts + pd.to_timedelta(offsets, unit="s")
    data_ent = data_reg + pd.to_timedelta(rng.integers(5, 180, size=n_orders), unit="m")
    data_criacao = data_ent + pd.to_timedelta(rng.integers(0, 60, size=n_orders), unit="m")
    data_inicio = data_criacao + pd.to_timedelta(rng.integers(15, 720, size=n_orders), unit="m")
    data_fim = data_inicio + pd.to_timedelta(rng.integers(20, 480, size=n_orders), unit="m")

    # ~35% das ordens compartilham ligações para simular reincidência
    n_ligacoes = max(1, int(n_orders * 0.55))
    ligacao_pool = np.array([f"{idx:015d}" for idx in range(1, n_ligacoes + 1)])
    id_ligacao = rng.choice(ligacao_pool, size=n_orders, replace=True).astype(object)

    polos_all = POLOS_ALVO + _OUT_OF_SCOPE_POLOS
    polo_probs = (0.31, 0.31, 0.34, 0.02, 0.02)
    cod_polo = rng.choice(polos_all, size=n_orders, p=polo_probs)

    cod_area = np.array(
        [rng.choice(_AREAS_POR_POLO[p]) for p in cod_polo],
        dtype=object,
    )
    cod_setor = np.array([f"A{rng.integers(1, 20):03d}B" for _ in range(n_orders)], dtype=object)
    cod_bacia = np.array([f"E{rng.integers(1, 25):03d}" for _ in range(n_orders)], dtype=object)
    cod_servico = rng.choice(LIST_CODS, size=n_orders, replace=True).astype(object)
    grupo_op = rng.choice(_GRUPOS_OP, size=n_orders, replace=True).astype(object)
    priori = rng.choice(_PRIORIDADES, size=n_orders, p=_PRIORIDADE_PROBS).astype(object)

    # Probabilidade realista de cancelamento baseada em regras observadas na EDA
    prazo = np.array([PRAZO_MAP[c] for c in cod_servico], dtype=float)
    logit = np.full(n_orders, -1.05, dtype=float)
    logit += np.where(np.isin(grupo_op, ("2", "3")), 1.05, 0.0)
    logit += np.where(grupo_op == "10", 0.35, 0.0)
    logit += np.where(priori == "22", 0.85, 0.0)
    logit += np.where(priori == "21", 0.45, 0.0)
    logit += np.where(prazo <= 48, 0.45, -0.55)
    logit += np.where(data_reg.dayofweek >= 5, 0.22, 0.0)
    logit += np.where((data_reg.hour < 8) | (data_reg.hour >= 18), 0.28, 0.0)
    logit += rng.normal(0.0, 0.35, size=n_orders)

    prob_cancel = 1.0 / (1.0 + np.exp(-logit))
    is_cancel = rng.random(size=n_orders) < prob_cancel
    cod_exec = np.where(is_cancel, "3.010", cod_servico).astype(object)

    df = pd.DataFrame(
        {
            "CODIGO": [f"{100000000 + i}" for i in range(n_orders)],
            "COD_POLO": cod_polo,
            "COD_AREA_SERVICO": cod_area,
            "COD_SETOR_ABAST": cod_setor,
            "COD_BACIA_ESGOT": cod_bacia,
            "COD_MUNICIPIO": rng.choice(("001", "002", "003"), size=n_orders),
            "COD_SERVICO": cod_servico,
            "COD_SERVICO_ETAPA": cod_servico,
            "COD_SERVICO_EXECUTADO": cod_exec,
            "ID_SERVICO": [f"SRV{i:07d}" for i in range(n_orders)],
            "ID_LIGACAO": id_ligacao,
            "GRUPO_SERVICO_OPERACIONAL": grupo_op,
            "GRUPO_SERVICO_195": grupo_op,
            "PRIORI": priori,
            "DATA_REG": data_reg,
            "DATAENT": data_ent,
            "DATA_CRIACAO_ETAPA": data_criacao,
            "DATA_INICIO_SERVICO": data_inicio,
            "DATA_FIM_SERVICO": data_fim,
        }
    )

    # Pequena fração de registros inválidos/nulos para testar a limpeza
    if n_orders >= 100:
        n_invalid = max(1, int(n_orders * 0.01))
        df.loc[rng.choice(n_orders, size=n_invalid, replace=False), "COD_BACIA_ESGOT"] = np.nan
        df.loc[rng.choice(n_orders, size=n_invalid, replace=False), "COD_SETOR_ABAST"] = np.nan
        df.loc[rng.choice(n_orders, size=max(1, n_invalid // 2), replace=False), "ID_LIGACAO"] = (
            "000000000000000"
        )

    return df


def main() -> None:
    """CLI para geração de base sintética em CSV."""
    parser = argparse.ArgumentParser(description="Gera dados sintéticos de ordens de serviço.")
    parser.add_argument("--n-orders", type=int, default=3000, help="Quantidade de ordens.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Semente aleatória.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/servicos_operacionais_sintetico.csv"),
        help="Caminho do CSV de saída.",
    )
    args = parser.parse_args()

    df = generate_synthetic_orders(n_orders=args.n_orders, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Base sintética salva em {args.output} ({len(df):,} linhas x {df.shape[1]} colunas)")


if __name__ == "__main__":
    main()
