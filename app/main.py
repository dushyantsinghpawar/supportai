# app/main.py
from pathlib import Path
import os
import json
import logging
import time

from dotenv import load_dotenv

# Load .env from project root (robust even when cwd varies)
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from .ingest import load_texts, chunk_text  # noqa: E402
from .rag_pipeline import RAGPipeline  # noqa: E402
from .types import AskRequest, AskResponse  # noqa: E402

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
    os.getenv("PROVIDER"),
    os.getenv("USE_RERANKER"),
    os.getenv("RERANK_MODEL"),
)


# Times every request and returns JSON on any unhandled exception (helps
# curl|json.tool). Deliberately logs only method/path/status/duration — never
# the request body. /ask payloads can contain sensitive personal disclosures
# (see the safety-detection path in rag_pipeline.py), so question/answer text
# is never written to logs.
#
# Note for /ask/stream: this measures time-to-first-byte (through retrieval),
# not total generation time — call_next() returns once the StreamingResponse
# object exists, before its body generator has been consumed.
@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    start = time.monotonic()
    try:
        response = await call_next(request)
    except Exception as e:
        logging.exception("Unhandled exception in request")
        return JSONResponse(
            status_code=500,
            content={"error": "internal_server_error", "detail": str(e)},
        )
    duration_ms = (time.monotonic() - start) * 1000
    logger.info("%s %s -> %d (%.0fms)", request.method, request.url.path, response.status_code, duration_ms)
    return response


# Build corpus at startup
docs_raw = load_texts()
chunked = []
for doc_id, text in docs_raw:
    for i, chunk in enumerate(chunk_text(text)):
        chunked.append((f"{doc_id}#chunk{i+1}", chunk))

pipe = RAGPipeline(chunked)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    history = [{"question": h.question, "answer": h.answer} for h in req.history]
    answer, expanded, cites = pipe.ask(req.question, k=req.k, history=history)
    return AskResponse(answer=answer, expanded_query=expanded, cites=cites)


@app.post("/ask/stream")
def ask_stream(req: AskRequest):
    """
    Server-Sent Events: a `meta` event (expanded_query + cites) fires first
    (retrieval/rerank already ran by then), followed by `token` events as the
    answer generates, then `done`. Retrieval+rerank take ~1-2s; the LLM
    generation calls are what dominate latency, so streaming the answer is
    what actually improves perceived responsiveness.
    """
    history = [{"question": h.question, "answer": h.answer} for h in req.history]
    expanded_query, cites, token_iter = pipe.ask_stream(req.question, k=req.k, history=history)

    def event_stream():
        yield f"event: meta\ndata: {json.dumps({'expanded_query': expanded_query, 'cites': cites})}\n\n"
        try:
            for chunk in token_iter:
                yield f"event: token\ndata: {json.dumps({'text': chunk})}\n\n"
        except Exception:
            logger.exception("Streaming generation failed")
            yield f"event: error\ndata: {json.dumps({'message': 'Generation failed'})}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
def health():
    return {"status": "ok"}


# Serve the built React frontend (frontend/dist) if present — this is what
# makes the Docker deploy a single service/URL. Registered last so it can't
# shadow the API routes above: FastAPI matches routes in registration order,
# and this mount only catches whatever isn't already handled (including "/").
# No-op for local dev, where the frontend isn't built and Vite serves it
# separately (see frontend/README or the root README's "Local development"
# section).
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
