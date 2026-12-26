# Model Card — Predição de Cancelamento de Serviços Operacionais

## 1. Visão Geral
- **Nome:** Operational Service Cancellation Risk (`xgboost_calibrated`)
- **Tipo:** Classificação binária supervisionada com calibração pós-treino (`Isotonic` / `Sigmoid`)
- **Momento da predição:** Abertura da ordem de serviço (`DATA_REG`)
- **Objetivo:** Apoiar a priorização preventiva de fiscalização de campo para reduzir cancelamentos, retrabalho e penalidades contratuais.

## 2. Escopo e Dados
- **Base de estudo (anonimizada, não versionada):** 54.613 ordens válidas nos polos contratuais `07`, `12` e `13` (período abr/2018 – abr/2020), taxa média de cancelamento de **30,25%**.
- **Target (`cancelado`):** `1` quando `COD_SERVICO_EXECUTADO` inicia com `'3'`; `0` caso contrário.
- **Esclarecimento sobre `PRIORI`:** nos dados reais (`01_eda.ipynb`), a coluna `PRIORI` assume os códigos **`10`, `20`, `21` e `22`** (com taxas de cancelamento crescentes: `27,9%` em `10`, `38,9%` em `21` e **`48,2%` em `22`**). Notas antigas nos notebooks mencionavam escala `1–4`, mas o pipeline modular utiliza os códigos reais em formato string/numérico.
- **Reprodutibilidade pública:** `src/data/synthetic.py` gera base sintética no mesmo schema para execução e testes sem expor dados sensíveis.

## 3. Validação e Métricas de Referência
- **Split temporal final:** Treino (`2018-04-01` → `2019-12-31`, 47.640 ordens) / Teste (`2020-01-01` → `2020-04-27`, 6.973 ordens).
- **Benchmark nos notebooks (54.613 ordens):**
  - XGBoost (campeão): CV 5-fold AUC-ROC `0,7660 ± 0,0071` / AP `0,5460 ± 0,0097` | Teste AUC-ROC **`0,7582`** / AP **`0,5542`**.
  - Random Forest: CV AUC-ROC `0,7646 ± 0,0080` / AP `0,5412 ± 0,0102`.
  - MLP PyTorch `[256, 128, 64, 32]`: CV AUC-ROC `0,7547 ± 0,0095` / AP `0,5299 ± 0,0118` | Teste AUC-ROC `0,7462` / AP `0,5451`.
  - Regressão Logística: CV AUC-ROC `0,7366 ± 0,0072` / AP `0,5078 ± 0,0074`.
  - DummyClassifier: CV AUC-ROC `0,5000` / AP `0,3010`.
- **Evolução implementada em `src/`:**
  - Substituição do `StratifiedKFold(shuffle=True)` por **`TimeSeriesSplit`** cronológico para evitar vazamento temporal dentro do treino.
  - Inclusão de **`LightGBM`** no benchmark de candidatos.
  - **Calibração pós-treino** (`CalibratedClassifierCV` + `FrozenEstimator`) medida por **Brier Score** e **ECE** para corrigir a distorção de probabilidades causada por `scale_pos_weight`.

## 4. Política Operacional de Decisão
A API traduz a probabilidade calibrada + contexto contratual em 3 ações:
- **`ACIONAR_FISCAL`:** probabilidade ≥ `high_risk_threshold` **ou** probabilidade ≥ `monitor_threshold` combinada com prioridade crítica (`PRIORI = "22"`) ou reincidência ≥ 2 ordens em 90 dias.
- **`MONITORAR`:** probabilidade na faixa intermediária `[monitor_threshold, high_risk_threshold)`.
- **`NORMAL`:** probabilidade < `monitor_threshold`.

Cada resposta de `POST /predict` inclui os **3 principais motivos SHAP locais** (`aumenta_risco` / `reduz_risco`).

## 5. Monitoramento e Limitações
- **Monitoramento:** `src/monitoring/drift.py` acompanha **PSI** por feature numérica, PSI do score e delta da taxa de alertas (`OK < 0,10`, `WARN 0,10–0,25`, `ALERT >= 0,25`).
- **Limitações conhecidas:**
  - O modelo não deve ser usado para decisões punitivas automáticas contra equipes ou prestadores sem revisão humana.
  - Mudanças de contrato, novas áreas geográficas ou alterações nos códigos de serviço exigem atualização de `src/config.py` e retreinamento.
  - Dados de texto livre (`OBSERVACAO`) estavam 100% nulos na base original e não compõem o modelo atual.
