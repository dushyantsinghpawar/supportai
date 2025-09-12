# app/main.py
from pathlib import Path
import os
import logging

from dotenv import load_dotenv

# Load .env from project root (robust even when cwd varies)
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .ingest import load_texts, chunk_text
from .rag_pipeline import RAGPipeline
from .types import AskRequest, AskResponse

app = FastAPI(title="SupportAI (Ollama/Gemini)")

# CORS (wide-open for local dev; tighten in prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # e.g., ["http://localhost:3000"]
    allow_methods=["*"],
    allow_headers=["*"],
)

# Log key env toggles at startup
logger = logging.getLogger("uvicorn.error")
logger.info(
    "ENV: PROVIDER=%s USE_RERANKER=%s RERANK_MODEL=%s",
    os.getenv("PROVIDER"), os.getenv("USE_RERANKER"), os.getenv("RERANK_MODEL")
)

# Return JSON on any unhandled exception (helps curl|json.tool)
@app.middleware("http")
async def error_wrapper(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        logging.exception("Unhandled exception in request")
        return JSONResponse(
            status_code=500,
            content={"error": "internal_server_error", "detail": str(e)},
        )

# Build corpus at startup
docs_raw = load_texts()
chunked = []
for doc_id, text in docs_raw:
    for i, chunk in enumerate(chunk_text(text)):
        chunked.append((f"{doc_id}#chunk{i+1}", chunk))

pipe = RAGPipeline(chunked)

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    answer, expanded, cites = pipe.ask(req.question, k=req.k)
    return AskResponse(answer=answer, expanded_query=expanded, cites=cites)

@app.get("/health")
def health():
    return {"status": "ok"}