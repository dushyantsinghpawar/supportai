# app/rag_pipeline.py
from typing import List, Tuple, Optional
import os
import math
import logging
import re  # ← for stripping numeric references like [10], [10–15], [1,2,3]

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

# Optional CE-based pruning
CE_MARGIN: float = float(os.getenv("CE_MARGIN", "8.0"))  # typical range 6–12

# ----------------------------
# Prompts
# ----------------------------
HYDE_PROMPT = """You are creating a short hypothetical answer to improve search recall.
Question: {q}
Write 3–4 concise sentences that a correct answer might contain. Avoid citations.
"""

ANSWER_PROMPT = """You are SupportAI. Answer the user's question using ONLY the provided sources.

Rules:
- After each factual claim, cite using [doc_id#chunk] exactly as provided (e.g., [academic_policies.txt#chunk1]).
- DO NOT include paper-style numeric references like [10], [311], [10–15], or [1, 2, 3]. Ignore them even if they appear in source snippets.
- If the sources don’t contain enough info, say what’s missing.

Question:
{q}

Top sources (doc_id :: text):
{sources}

Write a clear, 5–8 sentence answer with inline [doc_id#chunk] citations only.
"""

def _strip_numeric_refs(text: str) -> str:
    """
    Remove bracketed numeric refs like:
      [10], [311], [10-15], [1, 2, 3], [488,489]
    while keeping real citations that contain letters/slashes/# (our doc_id format).
    """
    # Matches brackets containing only digits, dashes, commas, spaces (no letters, no /, no #)
    return re.sub(r"\[(?:\s*\d+(?:\s*[-–]\s*\d+)?(?:\s*,\s*\d+)*\s*)\]", "", text)


class RAGPipeline:
    """
    RAG pipeline with:
      - HyDE expansion
      - Hybrid retrieval (Dense + BM25) fused by RRF
      - Optional cross-encoder reranking
      - Grounded answering with inline citations

    Override env toggles per instance:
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
        # Dense vector store
        self.vs = VectorStore()
        self.vs.add_documents(base_docs)
        self.vs.build()

        # BM25 (override-aware)
        self._bm25 = None
        eff_use_bm25 = USE_BM25 if use_bm25 is None else bool(use_bm25)
        if eff_use_bm25:
            bm25 = BM25Retriever()
            bm25.add_documents(base_docs)
            bm25.build()
            self._bm25 = bm25
            logger.info("BM25 enabled (override-aware) (RRF_K=%d, BM25_CANDIDATES=%d)", RRF_K, BM25_CANDIDATES)
        else:
            logger.info("BM25 disabled (override-aware)")

        # Reranker (override-aware)
        eff_use_reranker = USE_RERANKER if use_reranker is None else bool(use_reranker)
        eff_model = RERANK_MODEL if rerank_model is None else rerank_model
        self._rerank_candidates = RERANK_CANDIDATES if rerank_candidates is None else int(rerank_candidates)

        self._reranker = None
        if eff_use_reranker:
            from .rerankers.cross_encoder import CrossEncoderReranker  # lazy import
            self._reranker = CrossEncoderReranker(model_name=eff_model)
            logger.info("Reranker enabled (override-aware): %s", eff_model)
        else:
            logger.info("Reranker disabled (override-aware)")

    # Live ingestion: add new documents/chunks
    def add_documents(self, docs: List[Tuple[str, str]]):
        # Dense
        self.vs.add_documents(docs)
        self.vs.build()
        # BM25
        if getattr(self, "_bm25", None) is not None:
            self._bm25.add_documents(docs)
            self._bm25.build()

    # ----------------------------
    # Public API
    # ----------------------------
    def ask(
        self,
        question: str,
        k: int = 4,
        use_bm25: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
    ):
        k = max(1, int(k))

        # Effective flags per-call (no rebuilds)
        eff_use_bm25 = (self._bm25 is not None) if use_bm25 is None else bool(use_bm25)
        eff_use_reranker = (self._reranker is not None) if use_reranker is None else bool(use_reranker)
        logger.info("ASK flags: k=%d bm25=%s reranker=%s", k, eff_use_bm25, eff_use_reranker)

        # 1) HyDE
        hyde_text = generate(HYDE_PROMPT.format(q=question), temperature=0.2)

        # 2) Dense retrieval
        retrieval_k = max(8, k * 2, self._rerank_candidates if eff_use_reranker else 0)
        dense_hits = self.vs.search(hyde_text, k=retrieval_k)

        # 3) Optional BM25 on ORIGINAL question
        bm25_hits = []
        if eff_use_bm25 and self._bm25:
            bm25_k = max(8, k * 3, BM25_CANDIDATES)
            bm25_hits = self._bm25.search(question, k=bm25_k)

        # 4) Fuse (or dense-only)
        candidates = (
            self._rrf_fuse(dense_hits, bm25_hits, k=max(retrieval_k, BM25_CANDIDATES))
            if eff_use_bm25 and self._bm25 else dense_hits
        )

        # 5) Optional rerank
        pool = candidates[: (self._rerank_candidates if eff_use_reranker else len(candidates))]
        if eff_use_reranker and self._reranker:
            try:
                pool = self._reranker.rerank(question, pool, top_k=max(k, 10))
            except Exception:
                logger.exception("Reranker failed; falling back to fused ordering")

        # 6) Top-k (and CE-margin only if reranker ON)
        topk = pool[:k]
        if eff_use_reranker and self._reranker and topk and len(topk[0]) >= 4:
            top_ce = float(topk[0][3])
            topk = [t for t in topk if (len(t) >= 4 and (top_ce - float(t[3])) <= CE_MARGIN)][:k]

        # 7) Build sources
        src_block = self._build_sources_block(topk, max_chars=600)

        # 8) Compose
        answer = generate(ANSWER_PROMPT.format(q=question, sources=src_block), temperature=0.2)
        answer = _strip_numeric_refs(answer)  # ← remove stray [10]-style refs while keeping [doc#chunk]

        # 9) Cites
        cites = []
        for it in topk:
            did, txt = it[0], it[1]
            score = self._safe_float(it[2]) if len(it) >= 3 else 0.0
            rr = self._safe_float(it[3]) if (eff_use_reranker and len(it) >= 4) else None
            cites.append({"doc_id": did, "text": txt[:350], "score": score, "sim": score, "rerank_score": rr})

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