from typing import Optional, List
from pydantic import BaseModel

class AskRequest(BaseModel):
    question: str
    k: int = 4
    use_bm25: Optional[bool] = None
    use_reranker: Optional[bool] = None

class Cite(BaseModel):
    doc_id: str
    text: str
    score: float
    sim: float
    rerank_score: Optional[float] = None

class AskResponse(BaseModel):
    answer: str
    expanded_query: str
    cites: List[Cite]