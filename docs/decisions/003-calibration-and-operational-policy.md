# ADR 003 — Calibração de Probabilidades e Política de Custo Operacional

## Status
Aceito

## Contexto
Com desbalanceamento moderado (~30% de cancelamento), `XGBClassifier` usa `scale_pos_weight = n_neg / n_pos` para reforçar o aprendizado da classe positiva. Embora preserve ou melhore o ranking (AUC-ROC / AP), essa ponderação **infla artificialmente as probabilidades previstas**, comprometendo decisões baseadas em valor esperado (acionar fiscal vs. assumir risco de cancelamento).

## Decisão
1. Manter um par de artefatos no treino:
   - `xgboost_pipeline.joblib` (modelo base bruto, usado para **TreeSHAP** exato);
   - `calibrated_pipeline.joblib` (envolto em `CalibratedClassifierCV(FrozenEstimator(...))`, treinado em uma fatia temporal final de calibração).
2. Avaliar qualidade probabilística com **Brier Score** e **Expected Calibration Error (ECE)**.
3. Escolher o threshold operacional via minimização de custo explícito `cost_fp * FP + cost_fn * FN` (padrão `1:4`), combinando risco calibrado com regras contratuais (`PRIORI = "22"` e reincidência ≥ 2 em 90 dias) em `OperationalDecisionPolicy`.

## Consequências
- Probabilidades retornadas pela API refletem melhor a taxa real esperada de cancelamento.
- A política de negócio fica desacoplada do algoritmo e facilmente ajustável conforme a capacidade diária das equipes de fiscalização.
