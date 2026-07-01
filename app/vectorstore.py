# app/vectorstore.py
from typing import List, Tuple
import numpy as np
from .embeddings import embed_texts


class VectorStore:
    def __init__(self):
        self.docs: List[Tuple[str, str]] = []
        self.mat = None  # (N, D) float32 normalized

    def add_documents(self, docs: List[Tuple[str, str]]):
        self.docs.extend(docs)

    def _l2_normalize(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype="float32")
        # guard against all-zero or odd values
        np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.maximum(norms, np.float32(1e-12))
        X = X / norms
        # final guard
        np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return X.astype("float32", copy=False)

    def build(self):
        texts = [t for _, t in self.docs]
        embs = embed_texts(texts)
        self.mat = self._l2_normalize(embs)

    def search(self, query: str, k=6):
        if self.mat is None or not self.docs:
            return []
        q = self._l2_normalize(embed_texts([query]))
        sims = self.mat @ q.T  # (N,1)
        sims = sims[:, 0]
        k = min(k, len(sims))
        if k == 0:
            return []
        idxs = np.argpartition(-sims, range(k))[:k]
        idxs = idxs[np.argsort(-sims[idxs])]
        hits = []
        for idx in idxs:
            doc_id, text = self.docs[idx]
            score = float(sims[idx])
            # ensure finite score
            if not np.isfinite(score):
                score = 0.0
            hits.append((doc_id, text, score))
        return hits
