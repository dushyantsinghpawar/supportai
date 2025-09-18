# app/vectorstore.py
from __future__ import annotations

from typing import List, Tuple, Optional
import numpy as np

from .embeddings import embed_texts


class VectorStore:
    """
    Tiny in-memory dense vector index with cosine similarity.
    - Stores (doc_id, text) pairs
    - Builds an embedding matrix (L2-normalized)
    - Searches by dot-product = cosine similarity
    """

    def __init__(self) -> None:
        self.doc_ids: List[str] = []
        self.texts: List[str] = []
        self._embeddings: Optional["np.ndarray"] = None  # shape: (N, D)

    # ---------- utils ----------
    @staticmethod
    def _l2_normalize(X: "np.ndarray") -> "np.ndarray":
        # Avoid divide-by-zero; keep dims for broadcasting
        denom = np.linalg.norm(X, axis=1, keepdims=True)
        denom = np.where(denom == 0.0, 1.0, denom)
        return X / denom

    # ---------- public API ----------
    def add_documents(self, docs: List[Tuple[str, str]]) -> None:
        """
        Append documents to the store. Call build() after to (re)embed.
        docs: list of (doc_id, text)
        """
        if not docs:
            return
        for did, txt in docs:
            self.doc_ids.append(str(did))
            self.texts.append(str(txt))
        # Invalidate embeddings until build() is called again
        self._embeddings = None

    def build(self, batch_size: int = 64) -> None:
        """
        (Re)build the embedding matrix for all texts. Keeps everything in RAM.
        """
        if not self.texts:
            self._embeddings = None
            return

        # Simple batching to avoid provider timeouts on huge lists
        vecs: List["np.ndarray"] = []
        n = len(self.texts)
        for i in range(0, n, batch_size):
            chunk = self.texts[i : i + batch_size]
            E = embed_texts(chunk)  # (B, D)
            if E.ndim != 2:
                E = np.atleast_2d(E)
            vecs.append(E.astype("float32", copy=False))
        M = np.vstack(vecs).astype("float32", copy=False)

        # L2-normalize for cosine via dot product
        self._embeddings = self._l2_normalize(M)

    def search(self, query_text: str, k: int = 4) -> List[Tuple[str, str, float]]:
        """
        Return top-k as [(doc_id, text, score)] by cosine similarity.
        """
        if not self.texts:
            return []
        if self._embeddings is None:
            # Lazy-build if needed
            self.build()

        assert self._embeddings is not None  # for type checkers
        k = max(1, int(k))

        q = embed_texts([query_text])  # (1, D) or (D,)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        q = self._l2_normalize(q.astype("float32", copy=False))  # (1, D)

        # Cosine = dot product of normalized vectors
        sims = (self._embeddings @ q.T).ravel()  # (N,)

        # Top-k indices (descending)
        if k >= sims.size:
            idx = np.argsort(-sims)
        else:
            # partial sort for speed on large N
            idx_part = np.argpartition(-sims, k)[:k]
            idx = idx_part[np.argsort(-sims[idx_part])]

        results: List[Tuple[str, str, float]] = []
        for i in idx[:k]:
            results.append((self.doc_ids[int(i)], self.texts[int(i)], float(sims[int(i)])))
        return results