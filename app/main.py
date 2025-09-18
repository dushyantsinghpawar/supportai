# app/main.py
from pathlib import Path
import os
import logging
from typing import List, Tuple, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .ingest import load_texts, chunk_text
from .rag_pipeline import RAGPipeline
from .types import AskRequest, AskResponse
from .pdf_utils import extract_text_from_pdf  # expects (content_bytes, max_pages: Optional[int])

# -------- .env --------
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

# -------- App & CORS --------
app = FastAPI(title="SupportAI (Ollama/Gemini)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten for prod
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = logging.getLogger("uvicorn.error")
logger.info(
    "ENV: PROVIDER=%s USE_RERANKER=%s RERANK_MODEL=%s",
    os.getenv("PROVIDER"), os.getenv("USE_RERANKER"), os.getenv("RERANK_MODEL")
)

# -------- Error wrapper --------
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

# -------- Build initial corpus --------
docs_raw = load_texts()  # [(doc_id, full_text)]
chunked: List[Tuple[str, str]] = []
for doc_id, text in docs_raw:
    for i, ch in enumerate(chunk_text(text)):
        chunked.append((f"{doc_id}#chunk{i+1}", ch))

pipe = RAGPipeline(chunked)

# For UI/config visibility
_loaded_docs: List[str] = [d for (d, _) in docs_raw]  # base doc_ids only
UPLOAD_DIR = Path(__file__).resolve().parents[1] / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# -------- Helpers --------
def _text_from_upload(filename: str, raw: bytes, max_pages: int) -> str:
    ext = (Path(filename).suffix or "").lower()
    if ext == ".pdf":
        mp: Optional[int] = None if max_pages == 0 else int(max_pages)
        return extract_text_from_pdf(raw, mp)
    elif ext in (".txt", ".md"):
        return raw.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def _add_text_to_index(filename: str, text: str, doc_prefix: str) -> Tuple[str, int, str]:
    """
    Persist a normalized .txt copy, chunk, and add to indexes.
    Returns (base_id, chunks_added, saved_path)
    """
    if not text or not text.strip():
        return ("", 0, "")

    safe_name = Path(filename).stem
    out_txt = UPLOAD_DIR / f"{safe_name}.txt"
    out_txt.write_text(text, encoding="utf-8")

    base_id = f"{doc_prefix}/{safe_name}.txt"
    new_chunks: List[Tuple[str, str]] = []
    for i, ch in enumerate(chunk_text(text)):
        new_chunks.append((f"{base_id}#chunk{i+1}", ch))

    if new_chunks:
        pipe.add_documents(new_chunks)
        _loaded_docs.append(base_id)

    return (base_id, len(new_chunks), str(out_txt))

# -------- Routes --------
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/config")
def config():
    return {
        "provider": os.getenv("PROVIDER", "ollama"),
        "use_bm25": os.getenv("USE_BM25", "true").lower() == "true",
        "use_reranker": os.getenv("USE_RERANKER", "false").lower() == "true",
        "rerank_model": os.getenv("RERANK_MODEL", ""),
        "gen_model_ollama": os.getenv("GEN_MODEL_OLLAMA", ""),
        "emb_model_ollama": os.getenv("EMB_MODEL_OLLAMA", ""),
        "documents_count": len(_loaded_docs),
        "documents": _loaded_docs[-50:],
    }

@app.get("/documents")
def documents():
    return {"documents": _loaded_docs, "count": len(_loaded_docs)}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    answer, expanded, cites = pipe.ask(
        req.question,
        k=req.k,
        use_bm25=req.use_bm25,
        use_reranker=req.use_reranker,
    )
    return AskResponse(answer=answer, expanded_query=expanded, cites=cites)

# ---- Single-file upload (compatible with your last UI) ----
@app.post("/upload")
async def upload_paper(
    file: UploadFile = File(...),
    doc_prefix: str = Form(default="uploads"),
    max_pages: int = Form(default=0),  # 0 = all pages
):
    try:
        raw = await file.read()
        text = _text_from_upload(file.filename or "paper", raw, max_pages)
        base_id, n, saved_path = _add_text_to_index(file.filename or "paper", text, doc_prefix)
        if n == 0:
            return JSONResponse(status_code=400, content={"error": "empty_text", "detail": "No text extracted."})
        return {"ok": True, "doc_id": base_id, "chunks_added": n, "saved_as": saved_path}
    except ValueError as ve:
        return JSONResponse(status_code=400, content={"error": "unsupported_file_type", "detail": str(ve)})
    except Exception as e:
        logger.exception("Upload failed")
        return JSONResponse(status_code=500, content={"error": "upload_failed", "detail": str(e)})

# ---- Multi-file upload (nice for drag-drop in UI) ----
@app.post("/upload/papers")
async def upload_papers(
    files: List[UploadFile] = File(...),
    namespace: str = Form(default="uploads"),
    max_pages: int = Form(default=0),
):
    results = []
    total_chunks = 0
    for f in files:
        try:
            raw = await f.read()
            text = _text_from_upload(f.filename or "paper", raw, max_pages)
            base_id, n, saved = _add_text_to_index(f.filename or "paper", text, namespace)
            total_chunks += n
            results.append({"filename": f.filename, "doc_id": base_id, "chunks": n, "saved_as": saved})
        except ValueError as ve:
            results.append({"filename": f.filename, "error": "unsupported_file_type", "detail": str(ve)})
        except Exception as e:
            logger.exception("Upload (multi) failed for %s", f.filename)
            results.append({"filename": f.filename, "error": "upload_failed", "detail": str(e)})
    return {"ok": True, "files": results, "chunks_added": total_chunks}