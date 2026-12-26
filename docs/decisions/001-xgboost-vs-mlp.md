# ADR 001 — Escolha de Modelos de Árvore (XGBoost / LightGBM) sobre MLP PyTorch

## Status
Aceito

## Contexto
A arquitetura inicial previa comparar ensembles baseados em árvores com redes neurais MLP em PyTorch para prever o cancelamento de ordens de serviço a partir de 15 features tabulares estruturadas (3 categóricas e 12 numéricas/históricas) sobre 54.613 registros.

## Decisão
Adotar **XGBoost** como modelo campeão de produção (incluindo **LightGBM** no benchmark modular de `src/models/train.py`), mantendo `TabularMLP` em `src/models/mlp.py` para experimentação e comparação controlada.

## Evidências e Consequências
- No benchmark empírico, **XGBoost** superou todas as arquiteturas MLP testadas (`+1,2 pp` em AUC-ROC e `+0,9 pp` em AP no teste temporal; `+1,6 pp` em AUC e `+4,3 pp` em AP no CV).
- Variar a capacidade da MLP de `3.329` (`[64, 32]`) para `48.321` parâmetros (`[256, 128, 64, 32]`) não trouxe ganho mensurável, indicando saturação estrutural para o volume e formato tabular atuais.
- Árvores dispensam normalização numérica, treinam em segundos e habilitam **TreeSHAP** nativo para explicação local em tempo real no endpoint `POST /predict`.
- **Quando revisitar:** crescimento ≥ 10× no volume de ordens ou incorporação de dados não estruturados (texto/imagens).
