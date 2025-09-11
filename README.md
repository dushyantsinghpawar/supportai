```markdown
# SupportAI — Local RAG (Ollama/Gemini) with FastAPI + Streamlit

SupportAI is a small, production-style Retrieval-Augmented Generation (RAG) demo. It ingests policy documents, retrieves the most relevant chunks, uses a short HyDE step to improve recall, and composes a grounded answer with inline `[doc_id#chunk]` citations. It runs fully local with Ollama, or you can switch to Gemini via a `.env` setting.

Stack: FastAPI, Streamlit, provider-agnostic adapters (Ollama/Gemini), NumPy cosine index (no external DB).

---

## Features
- Local-first: works offline with Ollama (`llama3.1:8b` + `nomic-embed-text`).
- Provider switch: toggle to Gemini with one env var.
- Grounded answers: enforced `[doc_id#chunk]` citations.
- Transparent retrieval: shows the HyDE expanded query.
- Simple run: one API, one UI, Makefile targets.

---

## Project Structure
```

supportai/
├─ app/
│   ├─ main.py            # FastAPI entrypoint
│   ├─ rag\_pipeline.py    # HyDE + retrieval + answer composer
│   ├─ vectorstore.py     # NumPy cosine index (no FAISS required)
│   ├─ embeddings.py      # Embedding adapter (Ollama/Gemini)
│   ├─ llm.py             # Generation adapter (Ollama/Gemini)
│   ├─ ingest.py          # Load + chunk .txt docs
│   └─ types.py           # Pydantic models
├─ ui/
│   └─ app.py             # Streamlit demo
├─ data/sample\_docs/
│   ├─ academic\_policies.txt
│   └─ advising\_guide.txt
├─ requirements.txt
├─ Makefile
└─ README.md

````

---

## Architecture
```mermaid
flowchart LR
  A[Streamlit UI] -->|POST /ask| B(FastAPI)
  B --> C[HyDE (short hypothetical answer)]
  C --> D[Embeddings]
  D --> E[(Vector Index: NumPy cosine)]
  E --> F[Top-k Chunks]
  F --> G[Answer Composer (with citation rules)]
  G -->|answer + [doc_id#chunk]| A
````

---

## Setup

### 0) Prerequisites

* Conda (e.g., Miniforge) and Python 3.11
* Ollama installed and running for local mode, or a Gemini API key

### 1) Environment and dependencies

```bash
conda create -n supportai python=3.11 -y
conda activate supportai
pip install --upgrade pip
pip install -r requirements.txt
```

Note: The retrieval index uses NumPy only. If `faiss-cpu` is present in `requirements.txt` and causes issues, remove that line or install FAISS via conda (`conda install -c conda-forge faiss-cpu -y`). FAISS is not required.

### 2) Provider configuration (`.env`)

Create a `.env` file in the repo root:

```env
# 'ollama' or 'gemini'
PROVIDER=ollama

# Only for Gemini
GEMINI_API_KEY=your_api_key_here

# Ollama base URL
OLLAMA_BASE_URL=http://localhost:11434

# Model names
GEN_MODEL_OLLAMA=llama3.1:8b
EMB_MODEL_OLLAMA=nomic-embed-text
GEN_MODEL_GEMINI=gemini-1.5-flash
EMB_MODEL_GEMINI=text-embedding-004
```

### 3) Ollama models (local mode)

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

---

## Makefile Usage

List targets:

```bash
make help
```

Install Python dependencies:

```bash
make setup
```

Pull Ollama models:

```bash
make pull-ollama
# or override defaults:
# make pull-ollama GEN_MODEL=llama3.2:3b EMB_MODEL=nomic-embed-text
```

Run API:

```bash
make api
# Swagger: http://127.0.0.1:8000/docs
```

Run UI:

```bash
make ui
# Usually http://localhost:8501
```

Health check (if you added /health in app/main.py):

```bash
make health
```

Format/lint (optional):

```bash
make fmt
```

---

## Manual Run (alternative to Makefile)

Terminal 1:

```bash
uvicorn app.main:app --reload
```

Terminal 2:

```bash
streamlit run ui/app.py
```

---

## Using the App

In the Streamlit UI, try:

```
How can students appeal academic probation?
```

You’ll see the Answer, HyDE Expanded Query, and Citations with `[doc_id#chunk]`.

---

## API

Swagger UI at `/docs`.

`POST /ask`

```json
{ "question": "How can students appeal academic probation?", "k": 4 }
```

Response

```json
{
  "answer": "... grounded answer with [doc_id#chunk] citations ...",
  "expanded_query": "... HyDE text ...",
  "cites": [
    { "doc_id": "academic_policies.txt#chunk1", "text": "chunk preview...", "score": 0.91 }
  ]
}
```

---

## Troubleshooting

* `ollama: command not found`
  Install and launch Ollama; verify it runs at `http://localhost:11434`.
* Model missing
  Run `ollama pull llama3.1:8b` and `ollama pull nomic-embed-text`.
* `ModuleNotFoundError: requests` (for UI HTTP calls)
  `pip install requests`.
* Gemini errors
  Verify `GEMINI_API_KEY` and set `PROVIDER=gemini`.
* FAISS issues
  Not required; this repo uses a NumPy cosine index.

---

## License

MIT (add a LICENSE file if you want to open-source).

```

If you want any tweaks (different model defaults, an explicit License file, or a short “Recording” section) say the word and I’ll add them.
```