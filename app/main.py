from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .ingest import load_texts, chunk_text
from .rag_pipeline import RAGPipeline
from .types import AskRequest, AskResponse

app = FastAPI(title="SupportAI (Ollama/Gemini)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# Build corpus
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