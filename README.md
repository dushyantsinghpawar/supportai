# SupportAI — Local RAG (Ollama/Gemini) with Hybrid Retrieval + Reranking

SupportAI is a small, production-style Retrieval-Augmented Generation (RAG) service. It ingests plain-text docs, chunks them, retrieves with **dense + BM25** fused by **Reciprocal Rank Fusion (RRF)**, optionally **reranks** with a **cross-encoder**, and composes a grounded answer with explicit `[doc_id#chunk]` citations.
Runs fully local with **Ollama**, or switch to **Gemini** via `.env`.

**Stack:** FastAPI (API), Streamlit (UI), provider adapters (Ollama/Gemini), NumPy vector store (no external DB).

---

## Features

* **Local-first:** Ollama for generation and embeddings (`llama3.1:8b`, `nomic-embed-text`).
* **Hybrid retrieval:** **BM25 + dense** with **RRF** fusion to boost recall.
* **Reranker:** Optional cross-encoder (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2` or `BAAI/bge-reranker-base`) for sharper top-k.
* **HyDE expansion:** Short hypothetical answer to broaden recall.
* **Grounded answers:** Inline `[doc_id#chunk]` citations are enforced.
* **Simple ops:** One API, one UI, Makefile targets, `.env` config.

---

## Project Structure

```
supportai/
├─ app/
│  ├─ main.py                # FastAPI entrypoint (.env load, corpus build)
│  ├─ rag_pipeline.py        # HyDE → Hybrid (BM25+dense) → RRF → (CE) → compose
│  ├─ vectorstore.py         # In-memory dense index (NumPy cosine)
│  ├─ retrievers/
│  │   └─ bm25.py            # BM25 retriever (rank_bm25)
│  ├─ rerankers/
│  │   └─ cross_encoder.py   # Cross-encoder reranker (Transformers)
│  ├─ embeddings.py          # Embedding adapters (Ollama/Gemini)
│  ├─ llm.py                 # Generation adapters (Ollama/Gemini)
│  ├─ ingest.py              # Load + chunk .txt docs
│  └─ types.py               # Pydantic models
├─ ui/
│  └─ app.py                 # Streamlit demo
├─ scripts/
│  ├─ eval_ab.py             # Dense vs Rerank A/B
│  └─ eval_threeway.py       # Dense vs Hybrid vs Hybrid+CE
├─ data/
│  └─ sample_docs/
│      ├─ academic_policies.txt
│      └─ advising_guide.txt
├─ .env.example
├─ requirements.txt
├─ Makefile
└─ README.md
```

---

## Architecture

```mermaid
flowchart LR
  UI[Streamlit UI] -->|POST /ask| API[FastAPI]
  subgraph Retrieval
    HYDE[HyDE]
    DENSE[Dense search]
    BM25[BM25 search]
    FUSE[RRF fusion]
    CE[Cross-encoder rerank]
  end
  API --> HYDE
  HYDE --> DENSE
  HYDE --> BM25
  DENSE --> FUSE
  BM25 --> FUSE
  FUSE --> CE
  CE --> COMPOSE[Answer composer]
  COMPOSE --> RESP[JSON with citations]
  RESP --> UI
```

---

## Setup

### Prerequisites

* Python 3.11 (venv or conda)
* **Ollama** running for local mode (`ollama serve`), or a **Gemini** API key

### Create env + install deps

```bash
# venv or conda—pick one
python -m venv .venv && source .venv/bin/activate
# OR: conda create -n supportai python=3.11 -y && conda activate supportai

pip install --upgrade pip
pip install -r requirements.txt
```

### Configure provider (`.env`)

Copy the example and edit:

```bash
cp .env.example .env
```

Example:

```env
# Provider and models
PROVIDER=ollama                      # or: gemini
OLLAMA_BASE_URL=http://localhost:11434
GEN_MODEL_OLLAMA=llama3.1:8b
EMB_MODEL_OLLAMA=nomic-embed-text
GEN_MODEL_GEMINI=gemini-1.5-flash
EMB_MODEL_GEMINI=text-embedding-004
GEMINI_API_KEY=your_api_key_here     # only if PROVIDER=gemini

# Hybrid retrieval (BM25 + dense) with RRF fusion
USE_BM25=true
BM25_CANDIDATES=50
RRF_K=60

# Cross-encoder reranker
USE_RERANKER=true
RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2   # or BAAI/bge-reranker-base
RERANK_CANDIDATES=24
CE_MARGIN=8
```

> Do not commit your real `.env`. Use `.env.example` in Git.

### Pull Ollama models (local mode)

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

---

## Makefile Quickstart

```bash
make help          # list targets
make setup         # install Python deps
make pull-ollama   # pull default Ollama models
make api           # run FastAPI (http://127.0.0.1:8000, docs at /docs)
make ui            # run Streamlit UI (usually http://localhost:8501)
make health        # GET /health
make fmt           # format/lint (optional)
```

**Manual run (alternative):**

```bash
uvicorn app.main:app --reload
# in another terminal
streamlit run ui/app.py
```

---

## Using the App

In the UI, try:

```
How can students appeal academic probation?
```

You’ll see:

* **Answer** grounded in your docs with `[doc_id#chunk]`
* **Expanded query (HyDE)**
* **Citations** and short previews

**API example:**

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How can students appeal academic probation?","k":4}' | python -m json.tool
```

---

## Evaluation (optional)

Two small scripts to get a quality signal.

### A/B: Dense vs Rerank

`data/qa_eval.csv` (header required):

```csv
question,gold_doc,gold_phrase
How can students appeal academic probation?,academic_policies.txt,appeal
What are advising office hours?,advising_guide.txt,office hours
```

Run:

```bash
python -m scripts.eval_ab data/qa_eval.csv
```

### Three-way: Dense vs Hybrid vs Hybrid+CE

Add more rows (recommended), then:

```bash
python -u -m scripts.eval_threeway data/qa_eval.csv
```

You’ll get a CSV under `out/` and a printed summary:

```
Summary:
  dense       n=..  doc_hit@4=..  mrr@4=..  phrase_hit=..
  hybrid      n=..  doc_hit@4=..  mrr@4=..  phrase_hit=..
  hybrid+ce   n=..  doc_hit@4=..  mrr@4=..  phrase_hit=..
```

> Tip: If your corpus has very few chunks, lower `CHUNK_CHARS` in `app/ingest.py` to create a more discriminative retrieval task.

---

## API

**Swagger/OpenAPI:** `http://127.0.0.1:8000/docs`

### `POST /ask`

**Request**

```json
{ "question": "How can students appeal academic probation?", "k": 4 }
```

**Response**

```json
{
  "answer": "… grounded answer with [doc_id#chunk] …",
  "expanded_query": "… HyDE text …",
  "cites": [
    {
      "doc_id": "academic_policies.txt#chunk1",
      "text": "short preview",
      "score": 0.0325,
      "sim": 0.0325,
      "rerank_score": 5.77
    }
  ]
}
```

---

## Troubleshooting

* **`ollama: command not found`**
  Install from [https://ollama.com/](https://ollama.com/) and ensure `ollama serve` is running.

* **Models not found / missing**
  `ollama pull llama3.1:8b` and `ollama pull nomic-embed-text`.

* **macOS OpenMP warning** (`KMP_DUPLICATE_LIB_OK`)
  Run with:

  ```bash
  KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 make api
  ```

* **Gemini errors**
  Set `PROVIDER=gemini` and `GEMINI_API_KEY`, then restart the API.

* **FAISS issues**
  FAISS is **not required**; the vector store is NumPy-based.

---

## License

MIT — see [LICENSE](LICENSE).
