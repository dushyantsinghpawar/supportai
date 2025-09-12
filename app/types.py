# app/types.py
from typing import List, Optional
from pydantic import BaseModel

class AskRequest(BaseModel):
    question: str
    k: int = 4

class Cite(BaseModel):
    doc_id: str
    text: str
    score: float                 # legacy (same as sim)
    sim: Optional[float] = None  # cosine similarity from retrieval
    rerank_score: Optional[float] = None  # cross-encoder score

class AskResponse(BaseModel):
    answer: str
    expanded_query: str
    cites: List[Cite]