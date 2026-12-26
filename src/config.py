"""Constantes de negócio, schemas e configuração central do pipeline."""

from __future__ import annotations

RANDOM_STATE = 42
TEMPORAL_SPLIT_DATE = "2020-01-01"

# Apenas os polos monitorados contratualmente
POLOS_ALVO: tuple[str, ...] = ("07", "12", "13")

# Mapeamento oficial de prazo contratual (horas) para os 65 códigos de serviço
_PRAZO_GRUPOS: dict[int, tuple[str, ...]] = {
    24: (
        "1.010",
        "1.020",
        "1.030",
        "1.050",
        "1.060",
        "1.070",
        "1.180",
        "1.190",
        "1.250",
        "1.450",
        "1.470",
        "1.500",
        "1.501",
        "1.510",
        "1.511",
        "1.520",
        "1.530",
        "1.540",
        "1.550",
        "1.560",
        "1.570",
        "1.580",
        "1.590",
        "1.605",
        "1.620",
        "1.770",
        "2.010",
        "2.200",
        "2.210",
        "2.220",
        "2.230",
        "2.240",
        "2.250",
        "2.260",
        "2.270",
        "2.460",
        "2.462",
    ),
    48: ("1.601", "1.602", "1.603", "1.604", "1.608", "1.691"),
    72: ("2.080",),
    96: ("1.515", "1.555", "2.430", "2.470"),
    120: ("1.040", "1.270"),
    168: (
        "1.200",
        "1.230",
        "1.231",
        "1.240",
        "1.280",
        "1.710",
        "1.720",
        "1.740",
        "2.040",
        "2.090",
        "2.300",
        "2.310",
        "2.320",
        "2.330",
    ),
    240: ("1.044",),
}

PRAZO_MAP: dict[str, int] = {
    cod: horas for horas, codigos in _PRAZO_GRUPOS.items() for cod in codigos
}

LIST_CODS: tuple[str, ...] = tuple(PRAZO_MAP.keys())

STR_COLS: tuple[str, ...] = (
    "CODIGO",
    "COD_POLO",
    "COD_AREA_SERVICO",
    "COD_SETOR_ABAST",
    "COD_BACIA_ESGOT",
    "COD_MUNICIPIO",
    "COD_SERVICO",
    "COD_SERVICO_ETAPA",
    "COD_SERVICO_EXECUTADO",
    "ID_SERVICO",
    "ID_LIGACAO",
    "GRUPO_SERVICO_OPERACIONAL",
    "GRUPO_SERVICO_195",
    "PRIORI",
)

DATE_COLS: tuple[str, ...] = (
    "DATA_REG",
    "DATAENT",
    "DATA_CRIACAO_ETAPA",
    "DATA_INICIO_SERVICO",
    "DATA_FIM_SERVICO",
)

REQUIRED_NON_NULL_COLS: tuple[str, ...] = (
    "COD_SERVICO_EXECUTADO",
    "COD_BACIA_ESGOT",
    "COD_SETOR_ABAST",
    "COD_AREA_SERVICO",
)

CAT_COLS: list[str] = [
    "GRUPO_SERVICO_OPERACIONAL",
    "COD_AREA_SERVICO",
    "COD_SERVICO_ETAPA",
]

NUM_COLS: list[str] = [
    "prazo_horas",
    "priori_num",
    "hora_abertura",
    "dia_semana_num",
    "mes",
    "fim_de_semana",
    "fora_horario_com",
    "hist_n_ordens",
    "hist_n_cancelamentos",
    "hist_taxa_cancelamento",
    "hist_recencia_dias",
    "hist_reincidencia_90d",
]

FEATURE_COLS: list[str] = CAT_COLS + NUM_COLS
TARGET_COL = "cancelado"

FORBIDDEN_LEAKAGE_COLS: tuple[str, ...] = (
    "COD_SERVICO_EXECUTADO",
    "DATA_FIM_SERVICO",
    "duracao_servico_min",
    "atendido_no_prazo",
)
