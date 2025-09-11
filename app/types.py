from pydantic import BaseModel
from typing import List, Optional

class AskRequest(BaseModel):
    question: str
    k: int = 4

class Chunk(BaseModel):
    doc_id: str
    text: str
    score: float

class AskResponse(BaseModel):
    answer: str
    cites: List[Chunk]
    expanded_query: Optional[str] = None