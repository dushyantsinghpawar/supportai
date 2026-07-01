---
title: SupportAI
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# SupportAI — RAG academic-policy assistant (FastAPI + React)

> The YAML block above is Hugging Face Spaces config; GitHub ignores it when rendering this README. See [Deploy your own copy](#deploy-your-own-copy) to publish this repo as a Space.

SupportAI is a small, production-style Retrieval-Augmented Generation (RAG) demo. It ingests policy documents, retrieves the most relevant chunks with **hybrid search** (dense embeddings + BM25, fused via Reciprocal Rank Fusion), reorders them with a **cross-encoder reranker**, uses a short HyDE step to improve recall, and composes a grounded, **streamed** answer with inline citations. It runs fully local with Ollama, or you can switch to Gemini via a `.env` setting.

It's also more than a single-shot Q&A demo: non-question messages ("ok", "thanks") get a plain conversational reply instead of being forced through retrieval, prior turns are fed back into the prompt for context, and safety-critical disclosures (stalking, self-harm, abuse) are routed to a fixed, reviewed response instead of letting the LLM improvise — see [Design decisions](#design-decisions).

Stack: FastAPI, React + TypeScript + Tailwind (custom frontend, `frontend/`), provider-agnostic adapters (Ollama/Gemini), NumPy cosine index (no external DB), BM25 (`rank-bm25`), cross-encoder reranker (`BAAI/bge-reranker-base` via `transformers`). A Streamlit UI (`ui/app.py`) also ships as a lightweight secondary client.

**Live demo: [dushyantsinghpawar-supportai.hf.space](https://dushyantsinghpawar-supportai.hf.space/)** — running on a free Hugging Face CPU Space; first request after a period of inactivity may take ~30-60s to wake up. See [Deploy your own copy](#deploy-your-own-copy) to publish your own from this repo.

---

## Features
- Hybrid retrieval: dense (cosine) + lexical (BM25) fused with Reciprocal Rank Fusion, then optionally reranked with a cross-encoder — see [Evaluation](#evaluation) for measured impact.
- Streamed answers: tokens appear as they generate (Server-Sent Events) instead of a long wait for the full response — see [Design decisions](#design-decisions) for why this matters more than it sounds.
- Conversational, not just single-shot: chit-chat skips retrieval entirely, and prior turns are passed back into the prompt so follow-ups make sense.
- Safety-aware: crisis-related messages (stalking, self-harm, abuse) bypass the LLM entirely and get a fixed, reviewed response — no hallucinated resources, no confused refusals.
- Local-first: works offline with Ollama (`llama3.1:8b` + `nomic-embed-text`).
- Provider switch: toggle to Gemini with one env var (also the path used for the hosted demo).
- Grounded answers: enforced citations, rendered as clean numbered references in the UI (not raw filenames).
- Tested: unit tests for chunking, BM25, RRF fusion, the vector store, and the safety/conversational heuristics, run in CI on every push (backend + frontend build).
- One container: `Dockerfile` builds the React frontend and serves it from the same FastAPI process as the API.

---

## Project Structure
```

supportai/
├─ app/
│   ├─ main.py             # FastAPI entrypoint: /ask, /ask/stream (SSE), /health, serves frontend/dist
│   ├─ rag\_pipeline.py     # safety check -> conversational check -> HyDE + hybrid retrieval + rerank
│   ├─ vectorstore.py      # NumPy cosine index (no FAISS required)
│   ├─ embeddings.py       # Embedding adapter (Ollama/Gemini)
│   ├─ llm.py              # Generation adapter (Ollama/Gemini), incl. streaming
│   ├─ ingest.py           # Load + chunk .txt docs
│   ├─ types.py            # Pydantic models
│   ├─ retrievers/bm25.py  # Lexical (BM25) retriever
│   └─ rerankers/cross\_encoder.py  # Cross-encoder reranker
├─ frontend/               # React + TypeScript + Tailwind — the primary UI
│   └─ src/
│       ├─ App.tsx         # conversation state, localStorage persistence, SSE streaming
│       ├─ components/     # SearchHome, AnswerBlock, SourceChips, TopBar, BottomInput
│       └─ lib/            # api.ts (SSE client), citations.ts, storage.ts, types.ts
├─ ui/
│   └─ app.py              # Streamlit demo (lightweight secondary client)
├─ tests/                  # pytest unit tests (chunking, BM25, RRF, vector store, safety heuristics)
├─ scripts/
│   ├─ eval\_ab.py          # dense vs. rerank A/B evaluator
│   └─ eval\_threeway.py    # dense vs. hybrid vs. hybrid+CE evaluator (MRR)
├─ data/
│   ├─ sample\_docs/        # 8 synthetic university-support policy docs
│   └─ qa\_eval.csv         # eval question set used by the scripts above
├─ .github/workflows/ci.yml  # backend lint+test, frontend build, on every push/PR
├─ Dockerfile              # multi-stage: builds frontend, serves it + the API from one process
├─ requirements.txt
├─ requirements-dev.txt
├─ Makefile
└─ README.md

````

---

## Architecture
```mermaid
flowchart LR
  A[React UI] -->|question + history| B(POST /ask/stream, SSE)
  B --> S{Safety check}
  S -->|crisis keywords| SR[Fixed reviewed response]
  S -->|else| C{Looks conversational?}
  C -->|"ok / thanks / hi"| CR[Plain LLM reply, no retrieval]
  C -->|real question| D[HyDE: hypothetical answer]
  D --> E[Dense search: cosine over embeddings]
  B --> F[BM25 search: original question]
  E --> G[RRF fusion]
  F --> G
  G --> H[Cross-encoder rerank]
  H --> I[Top-k chunks]
  I --> J[Streamed answer with citations]
  SR --> A
  CR --> A
  J -->|tokens as generated| A
````

Two heuristic gates run before any retrieval happens: a safety check (stalking/self-harm/abuse keywords → fixed response, no LLM) and a conversational check (short non-questions → plain reply, no retrieval). Only real policy questions reach the retrieval pipeline. There, dense retrieval runs on the HyDE-expanded query (better recall for vague questions); BM25 runs on the original question (better precision for exact keywords/acronyms). Reciprocal Rank Fusion combines both ranked lists without needing comparable score scales, and the cross-encoder reranker — slower but far more accurate than either retriever alone — re-scores the fused candidates before the top-k are sent to the LLM, whose response streams back token-by-token. See [Design decisions](#design-decisions) for why, and [Evaluation](#evaluation) for measured numbers.

---

## Design decisions

**Why hybrid (dense + BM25) instead of dense-only?** Dense embeddings are good at semantic paraphrase ("dispute a grade I think is wrong" → *grade appeal*) but can miss exact keywords and acronyms (SAP, VPN, LOA) that aren't well represented in the embedding space. BM25 is the reverse: great at exact-term matches, poor at paraphrase. Fusing both with **Reciprocal Rank Fusion** (`score = Σ 1/(k + rank)`) combines their strengths without needing the two systems' raw scores to be on a comparable scale — RRF only looks at rank position, not score magnitude.

**Why add a cross-encoder reranker on top?** RRF fusion is still a cheap approximation — neither retriever ever reads the query and the passage together. A cross-encoder scores each (query, passage) pair jointly, which is much more accurate at distinguishing close calls (e.g. "academic probation appeal" vs. "grade appeal" vs. "SAP appeal" — three different `appeal` processes in this corpus). It's too slow to run over the whole corpus, so it only re-scores the top candidates RRF already narrowed down.

**Why HyDE for dense retrieval but the raw question for BM25?** HyDE (Hypothetical Document Embeddings) asks the LLM to sketch a plausible answer first, then embeds *that* — it tends to read more like the source documents than a short question does, which helps cosine similarity. BM25 instead wants the literal keywords the user typed, so it's run on the original question, not the HyDE expansion.

**Why stream the answer instead of just making retrieval faster?** Profiling showed retrieval + rerank take ~1-2s total; the two LLM generation calls (HyDE, then the answer) dominate latency (~15-30s locally on Ollama). Streaming doesn't reduce that total time, but it changes what the user experiences: tokens start appearing within a second or two instead of a blank spinner for the whole duration. Perceived responsiveness, not raw throughput, was the actual problem.

**Why a keyword short-circuit instead of just prompting the LLM to "be careful"?** Early testing surfaced two real failures: a non-question ("Ok") got forced through the cite-only-from-sources prompt and produced a confused response citing irrelevant retrieved docs, and a safety disclosure ("I'm being stalked") triggered the retrieval pipeline, which — having no relevant document — caused the LLM to fabricate a citation to a document that doesn't exist in the corpus. Prompting alone didn't reliably prevent either. Two cheap heuristics fixed both: a `_looks_conversational()` check (short, no "?") skips retrieval for chit-chat, and a `_is_safety_concern()` keyword check routes crisis language to a fixed, reviewed response with no LLM call at all — the safer choice than letting a model improvise on something this high-stakes. Neither is real NLU; both are documented as heuristics with known gaps in `app/rag_pipeline.py`.

## Evaluation

`scripts/eval_threeway.py` runs the same question set through three pipeline configurations — **dense-only**, **hybrid (BM25+dense)**, and **hybrid+CE rerank** — and reports doc-retrieval hit rate and MRR@4 (mean reciprocal rank of the correct source document) against `data/qa_eval.csv`: 23 questions over the 8-document sample corpus, deliberately mixed across semantic paraphrases (favor dense), exact-keyword/acronym queries (favor BM25), and close-call distractors like the three different "appeal" processes above (favor reranking).

```bash
python -u -m scripts.eval_threeway data/qa_eval.csv
```

| Variant             | doc_hit@4 | MRR@4 | phrase_hit |
|---------------------|:---------:|:-----:|:----------:|
| dense                | 1.000 | 1.000 | 0.913 |
| hybrid (BM25+dense)  | 1.000 | 0.978 | 0.913 |
| hybrid + CE rerank   | 1.000 | 1.000 | **1.000** |

*n=23 questions, k=4, on the 8-document sample corpus.*

The honest finding here: retrieval rank is largely **saturated** on this small corpus — dense embeddings alone already place the correct document at rank 1 for every question, so `doc_hit@4`/`MRR@4` don't differentiate much (plain RRF fusion even dips slightly to 0.978, likely from BM25 occasionally demoting the single best dense match). The real, measurable win is **`phrase_hit`** — whether the final answer actually contains the expected grounding phrase: hybrid+CE rerank hits **100%** vs. **91.3%** for both dense-only and hybrid-without-rerank. That's the cross-encoder doing its job on the close-call distractor questions (the three "appeal" processes, grade-appeal vs. probation-appeal, etc.) — getting the *right document* isn't the same as surfacing the *right passage within it* for the LLM to ground its answer on, and reranking measurably improves the latter even when the former was already solved.

The corpus and question set are synthetic and curated to be illustrative of these retrieval-strategy tradeoffs — this is a demonstration of *why* hybrid+rerank helps on the kinds of queries it's designed for, not a benchmark of general-purpose retrieval performance.

---

## Setup

### Prerequisites

* Conda (e.g., Miniforge) and Python 3.11
* Node.js 20+ (for the React frontend) — not needed if you only run the Streamlit client
* Ollama installed and running for local mode, or a Gemini API key
* Docker, only if you want to build/test the deployment image locally

### 1) Environment and dependencies

```bash
conda create -n supportai python=3.11 -y
conda activate supportai
pip install --upgrade pip
pip install -r requirements.txt
```

Note: The retrieval index uses NumPy only — no FAISS, Pinecone, or other vector DB required.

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
GEN_MODEL_GEMINI=gemini-2.5-flash
EMB_MODEL_GEMINI=models/gemini-embedding-001

# Hybrid retrieval (BM25 lexical search fused with dense via Reciprocal Rank Fusion)
USE_BM25=true
BM25_CANDIDATES=50
RRF_K=60

# Cross-encoder reranker (re-scores the fused candidates before answering)
USE_RERANKER=true
RERANK_MODEL=BAAI/bge-reranker-base
RERANK_CANDIDATES=24
CE_MARGIN=8
```

Copying `.env.example` to `.env` gives you these defaults already filled in.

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

Run the API:

```bash
make api
# Swagger: http://127.0.0.1:8000/docs
```

Run the frontend (primary UI, in a second terminal):

```bash
make web
# http://localhost:5173
```

Or the lightweight Streamlit client instead:

```bash
make ui
# Usually http://localhost:8501
```

Health check:

```bash
make health
```

Format/lint:

```bash
make fmt
make lint
```

---

## Manual Run (alternative to Makefile)

Terminal 1 — API:

```bash
uvicorn app.main:app --reload
```

Terminal 2 — React frontend (dev server, hot reload):

```bash
cd frontend
npm install
npm run dev
# http://localhost:5173, calling the API at http://localhost:8000
```

Or the Streamlit client instead of the React app:

```bash
streamlit run ui/app.py
```

---

## Using the App

Open the frontend and try:

```
How can students appeal academic probation?
```

You'll see the answer stream in with numbered citation badges, and a "Sources" panel above it showing which documents were retrieved. Try a follow-up like "thanks" or "ok" afterward — it replies conversationally instead of re-running retrieval.

---

## API

Swagger UI at `/docs`.

`POST /ask` — full response at once.

```json
{ "question": "How can students appeal academic probation?", "k": 4, "history": [] }
```

Response:

```json
{
  "answer": "... grounded answer with [doc_id#chunk] citations ...",
  "expanded_query": "... HyDE text ...",
  "cites": [
    { "doc_id": "academic_policies.txt#chunk1", "text": "chunk preview...", "score": 0.91 }
  ]
}
```

`POST /ask/stream` — same request shape, Server-Sent Events response: a `meta` event (`expanded_query` + `cites`, since retrieval has already finished by then), then `token` events as the answer generates, then `done`. This is what the React frontend uses.

`history` (both endpoints, optional) is a list of `{"question": ..., "answer": ...}` prior turns, most recent last — used for conversational continuity, not for changing what gets retrieved.

---

## Testing & CI

Unit tests cover the parts of the pipeline that don't need a live LLM provider: chunking (`app/ingest.py`), BM25 ranking, RRF fusion, the vector store (with embeddings mocked), and the safety/conversational heuristics. API-level integration tests are intentionally out of scope — `app/main.py` builds the pipeline at import time, which requires a live Ollama/Gemini provider; see the note in `tests/conftest.py`.

```bash
make test     # pytest -q
make lint     # flake8 app ui scripts tests
make fmt      # black
```

GitHub Actions (`.github/workflows/ci.yml`) runs the backend lint+test suite and a frontend build (`npm run build`, i.e. TypeScript type-check + Vite build) on every push and PR to `main`.

---

## Deploy your own copy

The live demo is a single [Hugging Face Space](https://huggingface.co/spaces) using the **Docker SDK** — the `Dockerfile` builds the React frontend and serves it, plus the API, from one FastAPI process on one URL (`app.mount("/", StaticFiles(...))` in `app/main.py`). To deploy your own:

1. Create a new HF Space → SDK: **Docker**.
2. In the Space's **Settings → Variables and secrets**, add:
   - `PROVIDER=gemini` (variable) — Ollama can't run on free hosting.
   - `GEMINI_API_KEY=<your key>` (secret) — get one free at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
   - `USE_RERANKER=true` (variable) — **important:** `.env.example`'s values are just a local template, never read by the deployed app. Every toggle defaults to its code-level default (`app/rag_pipeline.py`) unless you set it as a Space variable, and the reranker's default is `false`. Skipping this silently deploys without the cross-encoder — no error, just `rerank_score: null` in every response.
   - Optionally override `USE_BM25`, `RRF_K`, `CE_MARGIN`, etc. the same way.
3. Get the code there, either way:
   - **Git**: `git remote add hf-space https://huggingface.co/spaces/<you>/<space-name>` then `git push hf-space main`. One-time/manual push, not auto-sync — re-push after future changes, or wire up HF's GitHub Actions sync action for continuous deployment.
   - **API** (no git credentials needed): `huggingface_hub.HfApi().upload_folder(folder_path=".", repo_id="<you>/<space-name>", repo_type="space")` — this is what was actually used to deploy the live demo above. Exclude `.git`, `node_modules`, `frontend/dist`, and `.env` from whatever you upload (the Dockerfile rebuilds the frontend fresh).
4. First query after the Space wakes from sleep (free tier) may take ~30–60s while it loads the reranker model and builds the index — expected, not a bug.
5. After changing any secret/variable, **restart the Space** (Settings → Restart, or `HfApi().restart_space(repo_id)`) — a running container doesn't pick up new env vars until it restarts.

Verify the image locally before pushing — this is exactly what the Space runs:

```bash
make docker-build
docker run -p 7860:7860 --env-file .env -e PROVIDER=gemini supportai
# open http://localhost:7860
```

---

## License

MIT — see [LICENSE](LICENSE).