# ------- SupportAI Makefile -------
# Usage:
#   make help
#   make setup          # install Python deps
#   make pull-ollama    # download local models (if using Ollama)
#   make api            # start FastAPI
#   make ui             # start Streamlit UI
#   make health         # curl the /health endpoint
#   make fmt            # optional: format/lint
# ----------------------------------

.PHONY: help setup pull-ollama api ui health fmt

# Defaults; override on the command line if you like:
#   make pull-ollama GEN_MODEL=llama3.2:3b EMB_MODEL=nomic-embed-text
GEN_MODEL ?= llama3.1:8b
EMB_MODEL ?= nomic-embed-text

help:
	@echo "Targets:"
	@echo "  setup         Install Python dependencies (requirements.txt)"
	@echo "  pull-ollama   Pull Ollama models ($(GEN_MODEL), $(EMB_MODEL))"
	@echo "  api           Start FastAPI (http://127.0.0.1:8000)"
	@echo "  ui            Start Streamlit UI (http://localhost:8501)"
	@echo "  health        Curl the API /health endpoint"
	@echo "  fmt           Run ruff + black (optional)"

setup:
	pip install --upgrade pip
	pip install -r requirements.txt

pull-ollama:
	ollama pull $(GEN_MODEL)
	ollama pull $(EMB_MODEL)

api:
	uvicorn app.main:app --reload

ui:
	streamlit run ui/app.py

health:
	curl -s http://127.0.0.1:8000/health || true

fmt:
	python -m pip install ruff black || true
	ruff check --fix .
	black .