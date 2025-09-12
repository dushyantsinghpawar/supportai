# app/rag_pipeline.py
from typing import List, Tuple, Optional
import os
import math
import logging

from .vectorstore import VectorStore
from .llm import generate
from .retrievers.bm25 import BM25Retriever

logger = logging.getLogger("uvicorn.error")

# ----------------------------
# Configuration (via .env)
# ----------------------------
USE_RERANKER: bool = os.getenv("USE_RERANKER", "false").lower() == "true"
RERANK_MODEL: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_CANDIDATES: int = int(os.getenv("RERANK_CANDIDATES", "24"))

# Hybrid retrieval toggles
USE_BM25: bool = os.getenv("USE_BM25", "true").lower() == "true"
BM25_CANDIDATES: int = int(os.getenv("BM25_CANDIDATES", "50"))
RRF_K: int = int(os.getenv("RRF_K", "60"))  # reciprocal rank fusion hyperparam

# Optional CE-based pruning: drop citations too far below the top CE score
CE_MARGIN: float = float(os.getenv("CE_MARGIN", "8.0"))  # typical range 6–12

# ----------------------------
# Prompts
# ----------------------------
HYDE_PROMPT = """You are creating a short hypothetical answer to improve search recall.
Question: {q}
Write 3–4 concise sentences that a correct answer might contain. Avoid citations.
"""

ANSWER_PROMPT = """You are SupportAI. Answer the user's question using ONLY the provided sources.
- Cite with [doc_id] after each claim (e.g., [academic_policies.txt#chunk1]).
- If unsure from sources, say what's missing.

Question:
{q}

Top sources (doc_id :: text):
{sources}

Write a clear, 5–8 sentence answer with inline citations.
"""


class RAGPipeline:
    """
    RAG pipeline with:
      - HyDE expansion
      - Hybrid retrieval (Dense + BM25) fused by RRF
      - Optional cross-encoder reranking
      - Grounded answering with inline citations

    You can override env toggles per instance via __init__:
      use_bm25: Optional[bool]
      use_reranker: Optional[bool]
      rerank_model: Optional[str]
      rerank_candidates: Optional[int]
    """

    def __init__(
        self,
        base_docs: List[Tuple[str, str]],
        use_reranker: Optional[bool] = None,
        rerank_model: Optional[str] = None,
        rerank_candidates: Optional[int] = None,
        use_bm25: Optional[bool] = None,
    ):
        # ----------------------------
        # Dense vector store
        # ----------------------------
        self.vs = VectorStore()
        self.vs.add_documents(base_docs)
        self.vs.build()

        # ----------------------------
        # BM25 lexical index (override-aware)
        # ----------------------------
        self._bm25 = None
        eff_use_bm25 = USE_BM25 if use_bm25 is None else bool(use_bm25)
        if eff_use_bm25:
            bm25 = BM25Retriever()
            bm25.add_documents(base_docs)
            bm25.build()
            self._bm25 = bm25
            logger.info(
                "BM25 enabled (override-aware) (RRF_K=%d, BM25_CANDIDATES=%d)",
                RRF_K, BM25_CANDIDATES
            )
        else:
            logger.info("BM25 disabled (override-aware)")

        # ----------------------------
        # Reranker settings (override-aware)
        # ----------------------------
        eff_use_reranker = USE_RERANKER if use_reranker is None else bool(use_reranker)
        eff_model = RERANK_MODEL if rerank_model is None else rerank_model
        self._rerank_candidates = (
            RERANK_CANDIDATES if rerank_candidates is None else int(rerank_candidates)
        )

        self._reranker = None
        if eff_use_reranker:
            from .rerankers.cross_encoder import CrossEncoderReranker  # lazy import
            self._reranker = CrossEncoderReranker(model_name=eff_model)
            logger.info("Reranker enabled (override-aware): %s", eff_model)
        else:
            logger.info("Reranker disabled (override-aware)")

    # ----------------------------
    # Public API
    # ----------------------------
    def ask(self, question: str, k: int = 4):
        """
        HyDE -> hybrid retrieval (dense + BM25) -> RRF fusion
             -> (optional CE rerank) -> grounded answer.

        Returns:
            answer: str
            expanded_query (HyDE text): str
            cites: List[{
                "doc_id": str,
                "text": str,           # preview
                "score": float,        # retrieval score (fused if hybrid)
                "sim": float,          # alias of score for backward compat
                "rerank_score": float | None  # cross-encoder score if reranker is on
            }]
        """
        k = max(1, int(k))

        # 1) HyDE expansion (low temperature for stability)
        hyde_text = generate(HYDE_PROMPT.format(q=question), temperature=0.2)

        # 2) Dense retrieval on HyDE-expanded query
        retrieval_k = max(8, k * 2, self._rerank_candidates if self._reranker else 0)
        dense_hits = self.vs.search(hyde_text, k=retrieval_k)  # [(doc_id, text, score)]
        logger.info("dense_hits=%d", len(dense_hits))

        # 3) BM25 retrieval on the ORIGINAL question (lexical pairs better with raw)
        bm25_hits = []
        if self._bm25:
            bm25_k = max(8, k * 3, BM25_CANDIDATES)
            bm25_hits = self._bm25.search(question, k=bm25_k)
            logger.info("bm25_hits=%d", len(bm25_hits))

        # 4) RRF fusion (dense + BM25) or dense-only if BM25 disabled
        if self._bm25:
            candidates = self._rrf_fuse(dense_hits, bm25_hits, k=max(retrieval_k, BM25_CANDIDATES))
            logger.info(
                "fused_top3: %s",
                [(c[0], round(float(c[2]), 3)) for c in candidates[:3]]
            )
        else:
            candidates = dense_hits

        # 5) Optional cross-encoder rerank using the ORIGINAL question
        pool = candidates[: (self._rerank_candidates if self._reranker else len(candidates))]
        if self._reranker:
            try:
                pool = self._reranker.rerank(question, pool, top_k=max(k, 10))
                logger.info("tuple lens (first 5): %s", [len(c) for c in pool[:5]])
                logger.info(
                    "sample (top3): %s",
                    [
                        (c[0], round(float(c[2]), 3), round(float(c[3]), 3) if len(c) >= 4 else None)
                        for c in pool[:3]
                    ],
                )
            except Exception:
                logger.exception("Reranker failed; falling back to fused ordering")

        # 6) Trim to top-k and (optionally) drop weak cites by CE margin
        topk = pool[:k]
        if self._reranker and topk and len(topk[0]) >= 4:
            top_ce = float(topk[0][3])
            filtered = [t for t in topk if (len(t) >= 4 and (top_ce - float(t[3])) <= CE_MARGIN)]
            if filtered:
                topk = filtered[:k]

        # 7) Build compact, newline-safe source block
        src_block = self._build_sources_block(topk, max_chars=600)

        # 8) Compose grounded answer
        answer = generate(ANSWER_PROMPT.format(q=question, sources=src_block), temperature=0.2)

        # 9) Package citations (safe floats; expose both fused score and rerank_score)
        cites = []
        for item in topk:
            doc_id, txt = item[0], item[1]
            score = self._safe_float(item[2]) if len(item) >= 3 else 0.0
            rerank_score = self._safe_float(item[3]) if len(item) >= 4 else None
            cites.append({
                "doc_id": doc_id,
                "text": txt[:350],
                "score": score,     # retrieval (fused) score
                "sim": score,       # alias for backward compatibility
                "rerank_score": rerank_score,
            })

        return answer, hyde_text, cites

    # ----------------------------
    # Internal helpers
    # ----------------------------
    @staticmethod
    def _safe_float(x) -> float:
        try:
            xf = float(x)
            return xf if math.isfinite(xf) else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def _build_sources_block(
        docs: List[Tuple],  # supports 3- or 4-tuples
        max_chars: int = 600,
    ) -> str:
        lines: List[str] = []
        for entry in docs:
            doc_id, text = entry[0], entry[1]
            snippet = (text[:max_chars]).replace("\n", " ")
            lines.append(f"- {doc_id} :: {snippet}")
        return "\n".join(lines)

    @staticmethod
    def _rrf_fuse(
        a: List[Tuple[str, str, float]],
        b: List[Tuple[str, str, float]],
        k: int,
        rrf_k: int = RRF_K,
    ) -> List[Tuple[str, str, float]]:
        """
        Reciprocal Rank Fusion:
          score(doc) = sum_i 1 / (rrf_k + rank_i(doc))
        Inputs a, b are ranked lists of (doc_id, text, score).
        Returns a fused list of up to k items in descending fused score.
        """
        # Build rank maps (1-based ranks)
        rank_a = {a[i][0]: i + 1 for i in range(len(a))}
        rank_b = {b[i][0]: i + 1 for i in range(len(b))}
        text_map = {doc_id: text for doc_id, text, _ in a}
        text_map.update({doc_id: text for doc_id, text, _ in b})

        docs = set(rank_a.keys()) | set(rank_b.keys())
        fused = []
        for did in docs:
            r = 0.0
            if did in rank_a:
                r += 1.0 / (rrf_k + rank_a[did])
            if did in rank_b:
                r += 1.0 / (rrf_k + rank_b[did])
            fused.append((did, text_map.get(did, ""), r))

        fused.sort(key=lambda x: x[2], reverse=True)
        return fused[:k]