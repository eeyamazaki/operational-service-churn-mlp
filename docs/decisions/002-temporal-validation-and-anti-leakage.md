# ADR 002 — Validação Temporal (`TimeSeriesSplit`) e Prevenção de Data Leakage

## Status
Aceito

## Contexto
Ordens de serviço operacionais chegam em fluxo contínuo e apresentam deriva temporal na taxa de cancelamento (~26% a ~36% ao longo do período analisado). A primeira versão usava corte temporal apenas no teste final (`2020-01-01`), mas mantinha `StratifiedKFold(shuffle=True)` na validação cruzada interna do treino — permitindo que ordens futuras entrassem no treino de folds passados.

## Decisão
1. Adotar **`TimeSeriesSplit`** (janela expansiva cronológica) em `evaluate_temporal_cv()` como método oficial de validação interna.
2. Bloquear formalmente qualquer coluna pós-execução (`COD_SERVICO_EXECUTADO`, `DATA_FIM_SERVICO`, `duracao_servico_min`, `atendido_no_prazo`) por **dupla barreira**: `validate_no_leakage()` e contrato estrito **Pandera (`strict=True`)**.
3. Calcular features históricas exclusivamente com `shift(1)` e janela estrita `[t - 90 dias, t)` (`compute_reincidencia_90d` vetorizado em `O(N log N)` com `datetime64[ns]`), impedindo vazamento em empates de timestamp.

## Consequências
- As métricas de CV tornam-se mais realistas e alinhadas à performance futura em produção.
- A suíte de testes automatizados (`tests/test_features.py` e `tests/test_schemas.py`) impede regressões silenciosas de leakage.
