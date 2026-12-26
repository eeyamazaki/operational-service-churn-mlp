# Operational Service Cancellation — ML Engineering Pipeline

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-EB6E1F)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-2C9E4B)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Pandera](https://img.shields.io/badge/Pandera-Data_Contracts-0B5FFF)
![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-7C3AED)
![CI](https://github.com/eeyamazaki/operational-service-churn-mlp/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-green)

Pipeline completo de **ML Engineering** para **prever o cancelamento de ordens de serviço no momento da abertura** (`DATA_REG`) em uma operação de saneamento básico — com contratos de dados (**Pandera**), validação temporal (**`TimeSeriesSplit`**), comparação **XGBoost vs. LightGBM vs. PyTorch MLP**, **calibração de probabilidades** (Brier Score / ECE), **API FastAPI** com explicabilidade **SHAP local**, política operacional de acionamento de fiscal, monitoramento de **drift (PSI)**, **Docker**, **Makefile** e rastreamento opcional no **MLflow**.

---

## Arquitetura Ponta a Ponta

```mermaid
flowchart LR
    A["Ordens brutas\n(CSV / Sintético)"] --> B["Limpeza & Filtros\n(preprocessing.py)"]
    B --> C["Contrato Pandera\n(CLEANED_ORDERS_SCHEMA)"]
    C --> D["Features anti-leakage\n(shift(1) + 90d O(N log N))"]
    D --> E["Contrato Estrito\n(FEATURE_DATASET_SCHEMA)"]
    E --> F["TimeSeriesSplit CV\nLR · RF · LGBM · XGB · MLP"]
    F --> G["Calibração Temporal\nFrozenEstimator (Brier/ECE)"]
    G --> H[("Artefatos + MLflow\njoblib · metrics · ref_stats")]
    H --> I["FastAPI /predict\nDecisão + Top-3 SHAP"]
    H --> J["Monitor de Drift\nPSI Features & Score"]
```

---

## Objetivo e Política Operacional

A predição acontece no instante de abertura (`DATA_REG`) e alimenta uma política de decisão explícita (`OperationalDecisionPolicy`):

| Ação | Critério |
|---|---|
| **`ACIONAR_FISCAL`** | Probabilidade calibrada ≥ `high_risk_threshold` **ou** risco moderado combinado com `PRIORI = "22"` ou reincidência ≥ 2 ordens em 90 dias |
| **`MONITORAR`** | Probabilidade calibrada na faixa `[monitor_threshold, high_risk_threshold)` |
| **`NORMAL`** | Probabilidade calibrada < `monitor_threshold` |

> **Nota sobre `PRIORI`:** nos dados reais (`01_eda.ipynb`), a coluna `PRIORI` utiliza os códigos **`10`, `20`, `21` e `22`** (onde `22` apresenta taxa de cancelamento de **48,2%** vs. `27,9%` em `10`).

---

## Resultados do Benchmark (54.613 Ordens · Split Temporal `2020-01-01`)

Dataset operacional anonimizado (47.640 treino abr/2018–dez/2019 · 6.973 teste jan/2020–abr/2020 · taxa base de cancelamento 30,25%):

| Modelo | AUC-ROC (CV 5-fold) | Avg Precision (CV 5-fold) | AUC-ROC (Teste) | Avg Precision (Teste) |
|---|---:|---:|---:|---:|
| DummyClassifier | 0,5000 ± 0,0000 | 0,3010 ± 0,0000 | — | — |
| Regressão Logística | 0,7366 ± 0,0072 | 0,5078 ± 0,0074 | — | — |
| MLP Simples `[64, 32]` | 0,7544 ± 0,0097 | 0,5275 ± 0,0111 | — | — |
| MLP Média `[128, 64, 32]` | 0,7547 ± 0,0103 | 0,5301 ± 0,0128 | — | — |
| MLP Profunda `[256, 128, 64, 32]` | 0,7547 ± 0,0095 | 0,5299 ± 0,0118 | 0,7462 | 0,5451 |
| Random Forest | 0,7646 ± 0,0080 | 0,5412 ± 0,0102 | — | — |
| **XGBoost (Campeão)** | **0,7660 ± 0,0071** | **0,5460 ± 0,0097** | **0,7582** | **0,5542** |

> *Evolução em `src/models/train.py`:* além do benchmark original acima, o pipeline modular agora utiliza **`TimeSeriesSplit`** cronológico, inclui **`LightGBM`** entre os candidatos e aplica **calibração pós-treino** (`Isotonic` / `Sigmoid`) com avaliação de **Brier Score**, **ECE** e threshold ótimo por custo (`cost_fp`, `cost_fn`).

### Visualizações Principais

| MLP (PyTorch) vs. XGBoost (CV 5-fold) | Curvas ROC e Precision-Recall (Teste) |
|---|---|
| ![Comparação MLP vs XGBoost](docs/images/mlp_vs_xgboost.png) | ![Curvas ROC e PR](docs/images/curvas_roc_pr.png) |

#### Explicabilidade Global — SHAP Beeswarm
![SHAP Beeswarm](docs/images/shap_beeswarm.png)

---

## Quickstart (1 comando com Dados Sintéticos)

Os dados reais são confidenciais e **não são versionados**. O projeto inclui um gerador sintético no mesmo schema:

```bash
# Opção A — via Makefile
make install
make demo       # gera base sintética → limpa (Pandera) → features → treino + calibração
make api        # sobe FastAPI em http://localhost:8000/docs
make test-cov   # roda testes com coverage gate (>= 75%)
```

```bash
# Opção B — via Docker
docker build -t op-service-churn-api .
docker run -p 8000:8000 -v $(pwd)/reports/model_artifacts:/app/reports/model_artifacts op-service-churn-api
```

Para registrar o experimento no **MLflow**, execute:
```bash
python -m src.models.train --input data/processed/features_modelo.parquet --mlflow
```

---

## Exemplo da API (`POST /predict`)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "DATA_REG": "2020-02-15T20:30:00",
    "COD_SERVICO_ETAPA": "2.010",
    "PRIORI": "22",
    "GRUPO_SERVICO_OPERACIONAL": "3",
    "COD_AREA_SERVICO": "1301",
    "hist_n_ordens": 3,
    "hist_n_cancelamentos": 2,
    "hist_taxa_cancelamento": 0.67,
    "hist_recencia_dias": 12.0,
    "hist_reincidencia_90d": 2
  }'
```

Resposta estruturada com probabilidade calibrada, decisão operacional e os **3 principais motivos SHAP locais**:

```json
{
  "cancellation_probability": 0.6842,
  "decision": "ACIONAR_FISCAL",
  "decision_reason": "Probabilidade calibrada (68.42%) acima do limiar de alto risco (45%).",
  "high_risk_threshold": 0.45,
  "model_version": "xgboost_calibrated",
  "top_drivers": [
    {"feature": "GRUPO_SERVICO_OPERACIONAL", "feature_value": "3", "shap_impact": 0.8421, "direction": "aumenta_risco"},
    {"feature": "priori_num", "feature_value": 22, "shap_impact": 0.4105, "direction": "aumenta_risco"},
    {"feature": "prazo_horas", "feature_value": 24, "shap_impact": 0.2893, "direction": "aumenta_risco"}
  ]
}
```

Endpoints disponíveis: `GET /health`, `POST /predict`, `POST /predict/batch` (1–500 ordens).

---

## Estrutura do Projeto

```text
├── .github/workflows/ci.yml        # CI: ruff check, ruff format, pytest + coverage >= 75%
├── docs/
│   ├── model-card.md               # Model Card completo
│   ├── decisions/                  # ADRs arquiteturais (001, 002, 003)
│   └── images/                     # Gráficos exportados dos experimentos
├── notebooks/                      # 01_eda · 02_feature_engineering · 03_modeling · 04_mlp_pytorch
├── src/
│   ├── config.py                   # Constantes contratuais (65 serviços), schemas e features
│   ├── data/
│   │   ├── schemas.py              # Contratos Pandera (limpeza + schema estrito anti-leakage)
│   │   ├── preprocessing.py        # Limpeza, filtros de negócio e CLI
│   │   └── synthetic.py            # Gerador sintético no schema real
│   ├── features/
│   │   └── build_features.py       # Features temporais/históricas (O(N log N))
│   ├── models/
│   │   ├── calibration.py          # Brier Score, ECE, FrozenEstimator e threshold por custo
│   │   ├── mlp.py                  # TabularMLP (PyTorch) com early stopping
│   │   └── train.py                # TimeSeriesSplit, LGBM/XGB, calibração e MLflow
│   ├── inference/
│   │   └── predictor.py            # Preditor calibrado, política operacional e SHAP local
│   ├── api/
│   │   ├── schemas.py              # Contratos Pydantic v2
│   │   └── main.py                 # FastAPI + structlog + middleware de latência
│   └── monitoring/
│       └── drift.py                # PSI por feature/score e gate de alerta entre safras
├── tests/                          # Testes unitários, contratos, calibração, drift e API
├── Dockerfile
├── Makefile
├── pyproject.toml                  # Fonte única de dependências, ruff e pytest
└── requirements.txt
```

---

## Documentação Técnica e ADRs

- [Model Card](docs/model-card.md)
- [ADR 001 — XGBoost / LightGBM vs. MLP PyTorch](docs/decisions/001-xgboost-vs-mlp.md)
- [ADR 002 — Validação Temporal (`TimeSeriesSplit`) e Prevenção de Data Leakage](docs/decisions/002-temporal-validation-and-anti-leakage.md)
- [ADR 003 — Calibração de Probabilidades e Política de Custo Operacional](docs/decisions/003-calibration-and-operational-policy.md)

---

## Autor

**Erick Yamazaki** — [GitHub](https://github.com/eeyamazaki) · [LinkedIn](https://www.linkedin.com/in/erick-yamazaki/)
