# app/main.py
from __future__ import annotations

from pathlib import Path
import os
import logging
from typing import List, Tuple, Optional, Dict

from dotenv import load_dotenv
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .ingest import load_texts  # returns List[Tuple[str, str]] as (base_id, full_text)
from .rag_pipeline import RAGPipeline
from .types import AskRequest, AskResponse
from .pdf_utils import extract_text_from_pdf  # (content_bytes, max_pages: Optional[int])

# ------------------------------------------------------------------------------
# Environment and logging
# ------------------------------------------------------------------------------
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

logger = logging.getLogger("uvicorn.error")
logger.info(
    "ENV: PROVIDER=%s USE_RERANKER=%s RERANK_MODEL=%s USE_BM25=%s",
    os.getenv("PROVIDER"),
    os.getenv("USE_RERANKER"),
    os.getenv("RERANK_MODEL"),
    os.getenv("USE_BM25"),
)

# ------------------------------------------------------------------------------
# FastAPI app and CORS
# ------------------------------------------------------------------------------
app = FastAPI(title="SupportAI (Academic)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------------------
# Error wrapper
# ------------------------------------------------------------------------------
@app.middleware("http")
async def error_wrapper(request: Request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        logger.exception("Unhandled exception")
        return JSONResponse(
            status_code=500,
            content={"error": "internal_server_error", "detail": str(e)},
        )

# ------------------------------------------------------------------------------
# Corpus state and pipeline
# ------------------------------------------------------------------------------
SEED_DOCS: List[Tuple[str, str]] = load_texts()        # seed docs from data/sample_docs
CORPUS: List[Tuple[str, str]] = list(SEED_DOCS)        # active corpus (seed + uploads)
_loaded_docs: List[str] = [doc_id for (doc_id, _) in CORPUS]

# Upload & trash directories
UPLOAD_DIR = Path(__file__).resolve().parents[1] / "data" / "uploads"
TRASH_DIR = Path(__file__).resolve().parents[1] / "data" / ".trash"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
TRASH_DIR.mkdir(parents=True, exist_ok=True)

# Initial pipeline
pipe = RAGPipeline(CORPUS)

def _rebuild_pipeline() -> None:
    """Recreate the RAG pipeline from the current corpus."""
    global pipe
    pipe = RAGPipeline(CORPUS)
    logger.info("RAGPipeline rebuilt: %d documents", len(CORPUS))

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def _text_from_upload(filename: str, raw: bytes, max_pages: int) -> str:
    """Return extracted text for pdf/txt/md. max_pages=0 means all pages for PDFs."""
    ext = (Path(filename).suffix or "").lower()
    if ext == ".pdf":
        mp: Optional[int] = None if max_pages == 0 else int(max_pages)
        return extract_text_from_pdf(raw, mp)
    if ext in (".txt", ".md"):
        return raw.decode("utf-8", errors="ignore")
    raise ValueError(f"Unsupported file type: {ext}")

def _persist_and_register_upload(filename: str, text: str, doc_prefix: str) -> Dict[str, object]:
    """Persist normalized .txt, add to corpus/registry, rebuild pipeline."""
    if not text or not text.strip():
        return {"ok": False, "error": "empty_text", "detail": "No text extracted."}

    safe_name = Path(filename).stem
    out_txt = UPLOAD_DIR / f"{safe_name}.txt"
    out_txt.write_text(text, encoding="utf-8")

    base_id = f"{doc_prefix}/{safe_name}.txt"
    CORPUS.append((base_id, text))
    _loaded_docs.append(base_id)

    _rebuild_pipeline()
    return {"ok": True, "doc_id": base_id, "saved_as": str(out_txt)}

def _is_uploaded(base_id: str) -> bool:
    return base_id.startswith("uploads/")

def _uploaded_txt_path(base_id: str) -> Path:
    return UPLOAD_DIR / Path(base_id).name

def _trash_path(base_id: str) -> Path:
    return TRASH_DIR / Path(base_id).name

def _delete_from_system(base_id: str) -> Dict[str, object]:
    """Remove a doc from corpus and registry. Soft-delete uploads → .trash/."""
    if base_id not in _loaded_docs:
        return {"ok": False, "error": "not_found", "detail": "Document not found"}

    # Remove from corpus
    removed = False
    for i, (bid, _) in enumerate(list(CORPUS)):
        if bid == base_id:
            CORPUS.pop(i)
            removed = True
            break
    if not removed:
        try:
            _loaded_docs.remove(base_id)
        except ValueError:
            pass
        return {"ok": False, "error": "not_found", "detail": "Not found in corpus"}

    # Remove from registry
    try:
        _loaded_docs.remove(base_id)
    except ValueError:
        pass

    # Soft-delete uploads
    if _is_uploaded(base_id):
        src = _uploaded_txt_path(base_id)
        if src.exists():
            dest = _trash_path(base_id)
            try:
                src.rename(dest)
                logger.info("Moved %s to trash: %s", src, dest)
            except Exception as e:
                logger.warning("Failed to move %s to trash: %s", src, e)

    _rebuild_pipeline()
    return {"ok": True, "deleted": base_id}

# ------------------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------------------
@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}

@app.get("/config")
def config() -> Dict[str, object]:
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

@app.get("/data")
def list_data() -> Dict[str, object]:
    return {"documents": _loaded_docs, "count": len(_loaded_docs)}

@app.get("/documents")
def list_documents_alias() -> Dict[str, object]:
    return list_data()

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    answer, expanded, cites = pipe.ask(
        req.question,
        k=req.k,
        use_bm25=req.use_bm25,
        use_reranker=req.use_reranker,
    )
    return AskResponse(answer=answer, expanded_query=expanded, cites=cites)

@app.post("/upload")
async def upload_paper(
    file: UploadFile = File(...),
    doc_prefix: str = Form(default="uploads"),
    max_pages: int = Form(default=0),
):
    try:
        raw = await file.read()
        text = _text_from_upload(file.filename or "paper", raw, max_pages)
        result = _persist_and_register_upload(file.filename or "paper", text, doc_prefix)
        if not result.get("ok"):
            return JSONResponse(status_code=400, content=result)
        return {"ok": True, "doc_id": result["doc_id"], "saved_as": result["saved_as"]}
    except ValueError as ve:
        return JSONResponse(status_code=400, content={"error": "unsupported_file_type", "detail": str(ve)})
    except Exception as e:
        logger.exception("Upload failed")
        return JSONResponse(status_code=500, content={"error": "upload_failed", "detail": str(e)})

@app.post("/upload/papers")
async def upload_papers(
    files: List[UploadFile] = File(...),
    namespace: str = Form(default="uploads"),
    max_pages: int = Form(default=0),
):
    results = []
    for f in files:
        try:
            raw = await f.read()
            text = _text_from_upload(f.filename or "paper", raw, max_pages)
            results.append(_persist_and_register_upload(f.filename or "paper", text, namespace))
        except ValueError as ve:
            results.append({"ok": False, "error": "unsupported_file_type", "detail": str(ve), "filename": f.filename})
        except Exception as e:
            logger.exception("Upload failed for %s", f.filename)
            results.append({"ok": False, "error": "upload_failed", "detail": str(e), "filename": f.filename})
    return {"ok": any(r.get("ok") for r in results), "files": results}

@app.delete("/data")
def delete_data(path: str = Query(..., description="Base id like 'uploads/foo.txt' or 'sample_docs/bar.txt'")):
    res = _delete_from_system(path)
    if not res.get("ok"):
        if res.get("error") == "not_found":
            raise HTTPException(status_code=404, detail=res.get("detail", "Not found"))
        raise HTTPException(status_code=500, detail=res.get("detail", "Delete failed"))
    return {"ok": True, "deleted": res["deleted"]}

@app.delete("/documents")
def delete_documents_alias(path: str = Query(...)):
    return delete_data(path)