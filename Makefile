# Makefile for SupportAI

PY ?= python
UVICORN ?= uvicorn

# OpenMP guards (macOS + Conda) to avoid libomp clashes with PyTorch
# If you're on Linux and don't need these, you can remove them.
RUNTIME_ENV = KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

.PHONY: setup api ui format lint test clean

setup:
	@$(PY) -m pip install -U pip
	@$(PY) -m pip install -r requirements.txt

api:
	@$(RUNTIME_ENV) $(UVICORN) app.main:app --reload

ui:
	@streamlit run ui/app.py

format:
	@$(PY) -m black app ui tests

lint:
	@$(PY) -m flake8 app ui

test:
	@$(PY) -m pytest -q

clean:
	@find . -name "__pycache__" -type d -exec rm -rf {} +
	@find . -name "*.pyc" -delete