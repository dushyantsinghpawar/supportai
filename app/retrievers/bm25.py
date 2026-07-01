# app/retrievers/bm25.py
from typing import List, Tuple
from rank_bm25 import BM25Okapi
import re


def _basic_tokenize(text: str) -> List[str]:
    # lowercase, strip punctuation-ish, split on whitespace
    text = text.lower()
    # keep letters/numbers and basic separators; turn everything else into space
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    return text.split()


class BM25Retriever:
    """
    Lightweight BM25 retriever over chunked docs.
    API mirrors VectorStore.search: returns [(doc_id, text, score)].
    """

    def __init__(self) -> None:
        self.doc_ids: List[str] = []
        self.texts: List[str] = []
        self.tokenized: List[List[str]] = []
        self.bm25: BM25Okapi | None = None

    def add_documents(self, docs: List[Tuple[str, str]]) -> None:
        for did, txt in docs:
            self.doc_ids.append(did)
            self.texts.append(txt)
            self.tokenized.append(_basic_tokenize(txt))

    def build(self) -> None:
        if not self.tokenized:
            self.bm25 = None
            return
        self.bm25 = BM25Okapi(self.tokenized)

    def search(self, query: str, k: int = 20) -> List[Tuple[str, str, float]]:
        if not self.bm25 or not self.doc_ids:
            return []
        qtok = _basic_tokenize(query)
        scores = self.bm25.get_scores(qtok)  # list of floats, one per doc
        # take top-k indices by score
        idxs = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        out: List[Tuple[str, str, float]] = []
        for i in idxs:
            out.append((self.doc_ids[i], self.texts[i], float(scores[i])))
        return out
