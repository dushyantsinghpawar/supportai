# --- Stage 1: build the React frontend ---
FROM node:20-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- Stage 2: backend + built frontend, served by one FastAPI process ---
FROM python:3.11-slim

WORKDIR /app

# CPU-only torch wheel first — the default PyPI wheel pulls in ~2GB of CUDA
# libraries that are never used on Hugging Face's free CPU Spaces.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY data/ ./data/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

# Hugging Face Spaces containers may run with a read-only $HOME — the
# cross-encoder reranker downloads its weights via the HF cache at startup,
# so it needs somewhere writable regardless of which user the container runs as.
ENV HF_HOME=/tmp/hf_home
ENV TRANSFORMERS_CACHE=/tmp/hf_home/transformers

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
