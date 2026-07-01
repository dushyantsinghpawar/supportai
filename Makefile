# Makefile for SupportAI

PY ?= python
UVICORN ?= uvicorn
NPM ?= npm
GEN_MODEL ?= llama3.1:8b
EMB_MODEL ?= nomic-embed-text

# OpenMP guards (macOS + Conda) to avoid libomp clashes with PyTorch
# If you're on Linux and don't need these, you can remove them.
RUNTIME_ENV = KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

.PHONY: help setup api ui web fmt lint test clean pull-ollama health docker-build docker-run

help:
	@echo "Available targets:"
	@echo "  setup         Install Python dependencies"
	@echo "  pull-ollama   Pull required Ollama models (override GEN_MODEL/EMB_MODEL)"
	@echo "  api           Run the FastAPI backend (uvicorn --reload)"
	@echo "  ui            Run the Streamlit lightweight UI"
	@echo "  web           Run the React frontend dev server"
	@echo "  health        Curl the /health endpoint"
	@echo "  fmt           Format with black"
	@echo "  lint          Lint with flake8"
	@echo "  test          Run pytest"
	@echo "  docker-build  Build the Docker image"
	@echo "  docker-run    Run the Docker image locally (PROVIDER=gemini)"
	@echo "  clean         Remove __pycache__/*.pyc"

setup:
	@$(PY) -m pip install -U pip
	@$(PY) -m pip install -r requirements.txt

pull-ollama:
	@ollama pull $(GEN_MODEL)
	@ollama pull $(EMB_MODEL)

api:
	@$(RUNTIME_ENV) $(UVICORN) app.main:app --reload

ui:
	@streamlit run ui/app.py

web:
	@cd frontend && $(NPM) install && $(NPM) run dev

health:
	@curl -s http://127.0.0.1:8000/health

fmt:
	@$(PY) -m black app ui scripts tests

lint:
	@$(PY) -m flake8 app ui scripts tests

test:
	@$(PY) -m pytest -q

docker-build:
	@docker build -t supportai .

docker-run:
	@docker run -p 7860:7860 --env-file .env -e PROVIDER=gemini supportai

clean:
	@find . -name "__pycache__" -type d -exec rm -rf {} +
	@find . -name "*.pyc" -delete
