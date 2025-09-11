from typing import List, Tuple
import numpy as np
from .embeddings import embed_texts

class VectorStore:
    def __init__(self):
        self.docs: List[Tuple[str, str]] = []   # (doc_id, chunk_text)
        self.mat = None  # (N, D) float32, L2-normalized

    def add_documents(self, docs: List[Tuple[str, str]]):
        self.docs.extend(docs)

    def _l2_normalize(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype="float32")
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.maximum(norms, np.float32(1e-12))
        return X / norms

    def build(self):
        texts = [t for _, t in self.docs]
        embs = embed_texts(texts)                 # (N, D)
        self.mat = self._l2_normalize(embs)       # (N, D) normalized

    def search(self, query: str, k=6):
        if self.mat is None or not self.docs:
            return []
        q = self._l2_normalize(embed_texts([query]))  # (1, D)
        sims = self.mat @ q.T                         # (N, 1) cosine sims
        sims = sims[:, 0]
        k = min(k, len(sims))
        idxs = np.argpartition(-sims, range(k))[:k]
        idxs = idxs[np.argsort(-sims[idxs])]
        hits = []
        for idx in idxs:
            doc_id, text = self.docs[idx]
            hits.append((doc_id, text, float(sims[idx])))
        return hits
