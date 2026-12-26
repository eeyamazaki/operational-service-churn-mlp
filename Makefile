.PHONY: help install synthetic preprocess features train demo api drift test test-cov lint lint-fix clean

RAW_SYNTH ?= data/raw/servicos_operacionais_sintetico.csv
CLEANED   ?= data/processed/servicos_limpos.parquet
FEATURES  ?= data/processed/features_modelo.parquet
ARTIFACTS ?= reports/model_artifacts

help: ## Lista os alvos disponíveis
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "%-14s %s\n", $$1, $$2}'

install: ## Instala projeto e dependências de desenvolvimento/tracking
	pip install -e ".[tracking,dev]"

synthetic: ## Gera base sintética anonimizada no schema real
	python -m src.data.synthetic --n-orders 3000 --output $(RAW_SYNTH)

preprocess: ## Limpa e filtra ordens com validação Pandera
	python -m src.data.preprocessing --input $(RAW_SYNTH) --output $(CLEANED)

features: ## Gera matriz de features anti-leakage com contrato estrito
	python -m src.features.build_features --input $(CLEANED) --output $(FEATURES)

train: ## Treina com TimeSeriesSplit, calibra probabilidades e exporta artefatos
	python -m src.models.train --input $(FEATURES) --output-dir $(ARTIFACTS)

demo: synthetic preprocess features train ## Executa pipeline completo com dados sintéticos

api: ## Sobe API FastAPI localmente em http://localhost:8000/docs
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

drift: ## Avalia drift (PSI) usando a base de features atual como exemplo
	python -m src.monitoring.drift --reference $(FEATURES) --current $(FEATURES) --output reports/drift_report.json

test: ## Executa suíte de testes
	pytest tests/ -v

test-cov: ## Executa testes com relatório de cobertura
	pytest tests/ -v --cov=src --cov-report=term-missing --cov-fail-under=75

lint: ## Executa ruff check e ruff format --check
	ruff check src/ tests/
	ruff format --check src/ tests/

lint-fix: ## Corrige automaticamente problemas de lint e formatação
	ruff check --fix src/ tests/
	ruff format src/ tests/

clean: ## Remove caches e artefatos temporários
	rm -rf __pycache__ .pytest_cache .ruff_cache htmlcov .coverage reports/model_artifacts
