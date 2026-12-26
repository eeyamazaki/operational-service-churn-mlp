# Modelo Preditivo de Cancelamento de Serviços Operacionais

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-EB6E1F)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-7C3AED)
![CI](https://github.com/eeyamazaki/operational-service-churn-mlp/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-green)

Projeto de Ciência de Dados e ML Engineering para **prever o cancelamento de ordens de serviço no momento da abertura** (`DATA_REG`) em uma operação de saneamento básico, comparando modelos lineares, ensembles baseados em árvore (**Random Forest** e **XGBoost**) e redes neurais **MLP em PyTorch**, com validação temporal e explicabilidade via **SHAP**.

---

## Objetivo de Negócio

Com base na probabilidade estimada de cancelamento e nas regras de prioridade do contrato (reincidência de reclamação, ouvidoria/PROCON), a operação pode **acionar um fiscal preventivamente** para vistoriar a execução — reduzindo retrabalho, penalidades contratuais e reclamações de clientes.

---

## Resultados Comparativos

Dataset operacional anonimizado (após filtros contratuais e limpeza): **54.613 ordens** (30,25% de cancelamento), com **split temporal** em `2020-01-01` (47.640 treino / 6.973 teste).

| Modelo | AUC-ROC (CV 5-fold) | Avg Precision (CV 5-fold) | AUC-ROC (Teste) | Avg Precision (Teste) |
|---|---:|---:|---:|---:|
| DummyClassifier | 0,5000 ± 0,0000 | 0,3010 ± 0,0000 | — | — |
| Regressão Logística | 0,7366 ± 0,0072 | 0,5078 ± 0,0074 | — | — |
| MLP Simples `[64, 32]` | 0,7544 ± 0,0097 | 0,5275 ± 0,0111 | — | — |
| MLP Média `[128, 64, 32]` | 0,7547 ± 0,0103 | 0,5301 ± 0,0128 | — | — |
| MLP Profunda `[256, 128, 64, 32]` | 0,7547 ± 0,0095 | 0,5299 ± 0,0118 | 0,7462 | 0,5451 |
| Random Forest | 0,7646 ± 0,0080 | 0,5412 ± 0,0102 | — | — |
| **XGBoost (Campeão)** | **0,7660 ± 0,0071** | **0,5460 ± 0,0097** | **0,7582** | **0,5542** |

### Visualizações Principais

#### Comparação MLP (PyTorch) vs. XGBoost (CV 5-fold)
![Comparação MLP vs XGBoost](docs/images/mlp_vs_xgboost.png)

#### Curvas ROC e Precision-Recall — XGBoost no Teste Temporal
![Curvas ROC e PR](docs/images/curvas_roc_pr.png)

#### Explicabilidade Global — SHAP Beeswarm
![SHAP Beeswarm](docs/images/shap_beeswarm.png)

### Principais Conclusões Empíricas

- **Por que XGBoost superou a MLP PyTorch:** as três arquiteturas MLP (de 3,3k a 48,3k parâmetros) convergiram para desempenho praticamente idêntico (~0,755 AUC-ROC no CV). Para dados tabulares estruturados nessa escala (~55k ordens), modelos baseados em árvores capturam melhor interações discretas, treinam muito mais rápido e oferecem explicabilidade nativa via TreeSHAP.
- **Trade-off operacional de threshold:** no teste temporal do XGBoost, thresholds baixos (`0,10–0,30`) atingem Recall acima de **93%**, ideais quando o custo de um cancelamento não detectado (FN) é muito alto; thresholds maiores priorizam precisão quando a capacidade de fiscalização (FP) é limitada.

---

## Estrutura do Projeto

```text
├── .github/workflows/ci.yml      # CI (ruff check, ruff format, pytest)
├── docs/images/                  # Gráficos exportados dos experimentos
├── notebooks/
│   ├── 01_eda.ipynb              # Análise exploratória e regras contratuais
│   ├── 02_feature_engineering.ipynb  # Engenharia de features anti-leakage
│   ├── 03_modeling.ipynb         # Baselines, RF, XGBoost, threshold e SHAP
│   └── 04_mlp_pytorch.ipynb      # Comparativo empírico com MLP PyTorch
├── src/
│   ├── config.py                 # Constantes contratuais, schemas e features
│   ├── data/
│   │   ├── preprocessing.py      # Carregamento, limpeza, filtros e CLI
│   │   └── synthetic.py          # Gerador de dados sintéticos reprodutível
│   ├── features/
│   │   └── build_features.py     # Features temporais/históricas (O(N log N))
│   └── models/
│       ├── mlp.py                # TabularMLP (PyTorch) e early stopping
│       └── train.py              # CV, split temporal, threshold e exportação
├── tests/
│   ├── test_preprocessing.py     # Testes de regras de negócio e limpeza
│   ├── test_features.py          # Testes anti-leakage e reincidência 90d
│   └── test_models.py            # Testes unitários e smoke test ponta a ponta
├── .gitattributes
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart Reprodutível (com Dados Sintéticos)

Os dados reais são confidenciais e **não são versionados** no repositório. Para reproduzir o pipeline completo ponta a ponta com dados sintéticos no mesmo schema:

```bash
# 1. Instalar dependências (incluindo pytest e ruff)
pip install -e ".[dev]"

# 2. Gerar base sintética anonimizada
python -m src.data.synthetic --n-orders 3000 --output data/raw/servicos_operacionais_sintetico.csv

# 3. Limpar e filtrar pelas regras contratuais
python -m src.data.preprocessing \
  --input data/raw/servicos_operacionais_sintetico.csv \
  --output data/processed/servicos_limpos.parquet

# 4. Construir dataset de features (com verificação anti-leakage)
python -m src.features.build_features \
  --input data/processed/servicos_limpos.parquet \
  --output data/processed/features_modelo.parquet

# 5. Treinar, validar temporalmente e salvar artefatos
python -m src.models.train \
  --input data/processed/features_modelo.parquet \
  --output-dir reports/model_artifacts \
  --include-mlp

# 6. Rodar lint, formatação e testes
ruff check src/ tests/
ruff format --check src/ tests/
pytest tests/ -v
```

> Para executar sobre uma base real, substitua o `--input` do passo 3 pelo caminho do arquivo CSV bruto (`data/raw/servicos_operacionais.csv`).

---

## Regras de Negócio e Anti-Leakage

### Escopo Contratual
- **Polos monitorados:** `07`, `12` e `13`.
- **Serviços elegíveis:** 65 códigos (`COD_SERVICO_ETAPA`) com impacto direto em indicadores de desempenho e remuneração.
- **Prazos contratuais (`prazo_horas`):**

| Prazo | Códigos de Serviço |
|---|---|
| 24h | `1.010`, `1.020`, `1.030`, `1.050`, `1.060`, `1.070`, `1.180`, `1.190`, `1.250`, `1.450`, `1.470`, `1.500`, `1.501`, `1.510`, `1.511`, `1.520`, `1.530`, `1.540`, `1.550`, `1.560`, `1.570`, `1.580`, `1.590`, `1.605`, `1.620`, `1.770`, `2.010`, `2.200`, `2.210`, `2.220`, `2.230`, `2.240`, `2.250`, `2.260`, `2.270`, `2.460`, `2.462` |
| 48h | `1.601`, `1.602`, `1.603`, `1.604`, `1.608`, `1.691` |
| 72h | `2.080` |
| 96h | `1.515`, `1.555`, `2.430`, `2.470` |
| 120h | `1.040`, `1.270` |
| 168h | `1.200`, `1.230`, `1.231`, `1.240`, `1.280`, `1.710`, `1.720`, `1.740`, `2.040`, `2.090`, `2.300`, `2.310`, `2.320`, `2.330` |
| 240h | `1.044` |

### Target e Limpeza
- **`cancelado = 1`** → `COD_SERVICO_EXECUTADO` inicia com `'3'`
- **`cancelado = 0`** → serviço executado normalmente
- Registros com `ID_LIGACAO` inválido (`NaN` ou `'000000000000000'`), `DATA_INICIO_SERVICO` nula ou nulos em `COD_SERVICO_EXECUTADO`, `COD_BACIA_ESGOT`, `COD_SETOR_ABAST` e `COD_AREA_SERVICO` (< 0,5%) são removidos.

### Features Válidas (Instante da Abertura `DATA_REG`)

| Feature | Origem | Descrição |
|---|---|---|
| `GRUPO_SERVICO_OPERACIONAL`, `COD_AREA_SERVICO`, `COD_SERVICO_ETAPA` | Categórica | Encoding feito via `TargetEncoder` dentro do pipeline/CV |
| `prazo_horas`, `priori_num` | Serviço | Prazo contratual e prioridade definida na abertura |
| `hora_abertura`, `dia_semana_num`, `mes`, `fim_de_semana`, `fora_horario_com` | Temporal | Derivadas exclusivamente de `DATA_REG` |
| `hist_n_ordens`, `hist_n_cancelamentos`, `hist_taxa_cancelamento`, `hist_recencia_dias`, `hist_reincidencia_90d` | Histórica | Calculadas estritamente sobre ordens **anteriores** da mesma ligação (`shift(1)` e janela `[t - 90d, t)`) |

> **Data leakage bloqueado por teste automatizado:** `COD_SERVICO_EXECUTADO`, `DATA_FIM_SERVICO`, `duracao_servico_min` e `atendido_no_prazo` são validadas e barradas por `validate_no_leakage()`.

---

## Autor

**Erick Yamazaki** — [GitHub](https://github.com/eeyamazaki) · [LinkedIn](https://www.linkedin.com/in/erick-yamazaki/)
