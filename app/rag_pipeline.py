# app/rag_pipeline.py
from typing import Dict, List, Tuple, Optional
import os
import math
import logging

from .vectorstore import VectorStore
from .llm import generate, generate_stream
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

# How many prior turns to feed back into the prompt for conversational continuity
MAX_HISTORY_TURNS: int = int(os.getenv("MAX_HISTORY_TURNS", "4"))

# ----------------------------
# Prompts
# ----------------------------
HYDE_PROMPT = """You are creating a short hypothetical answer to improve search recall.
Question: {q}
Write 3–4 concise sentences that a correct answer might contain. Avoid citations.
"""

ANSWER_PROMPT = """You are SupportAI, continuing a conversation with a student about academic policies.
{history}
Answer the user's new question using ONLY the provided sources below.
- Cite with square brackets after each claim, exactly like this: [academic_policies.txt#chunk1].
  Always use square brackets [ ], never parentheses ( ). Only cite doc_ids that appear in
  "Top sources" below — never invent a doc_id or reference a document that wasn't provided.
- If the sources don't cover the question, say so plainly in normal text (e.g. "our policy
  documents don't cover that"). Do not invent a citation for the gap.

New question:
{q}

Top sources (doc_id :: text):
{sources}

Write a clear, 5–8 sentence answer with inline citations.
"""

# Used when the latest message doesn't look like a policy question (a greeting,
# acknowledgment, "thanks", etc.) — skips retrieval entirely so chit-chat doesn't
# get forced through the cite-only-from-sources answer prompt above.
CONVERSATIONAL_PROMPT = """You are SupportAI, a friendly assistant for university academic policies \
(probation appeals, financial aid, registration, housing, tech support, and more).
{history}
The user just said: "{q}"

This doesn't look like a policy question that needs looking anything up. Respond naturally and \
briefly (1-2 sentences), like a person in a conversation — don't force citations or a "here are the \
sources" structure. If it fits naturally, you can invite them to ask about academic policies.
"""

# Safety-critical topics (stalking, self-harm, abuse, violence) get a fixed,
# reviewed response instead of an LLM-generated one — this corpus has no
# document covering personal safety, and letting the model improvise here
# risks inventing resources/citations that don't exist (observed in testing:
# it fabricated a citation to a nonexistent "counseling_services.txt") or
# producing a confusing/unhelpful refusal from the provider's own safety
# filter (also observed: Gemini responded to a molestation disclosure with
# "I cannot provide information that could be used to harm or harass
# someone" — clearly misreading a victim's message as a request to harm).
# A canned response is the safer engineering choice for anything this
# high-stakes.
#
# This is a keyword heuristic, not a safety classifier — it will miss
# phrasings not on this list. A production system should use a dedicated
# moderation/classification model here instead; this is a reasonable floor
# for a demo, not a claim of complete coverage.
SAFETY_KEYWORDS = [
    "stalk",
    "being followed",
    "harass",
    "abus",  # catches abuse/abusive/abusing/abused
    "molest",  # catches molest/molested/molesting/molestation
    "groped",
    "assault",
    "rape",
    "raped",
    "trafficking",
    "kidnap",
    "abduct",
    "suicide",
    "suicidal",
    "kill myself",
    "self harm",
    "self-harm",
    "hurt myself",
    "hurting me",
    "overdose",
    "domestic violence",
    "threatened me",
    "threatening me",
    "in danger",
    "unsafe",
    "want to die",
]

SAFETY_RESPONSE = (
    "I'm really sorry you're dealing with this. This isn't something an automated policy assistant "
    "is equipped to help with, and I don't want to guess or point you to the wrong resource.\n\n"
    "If you're in immediate danger, please call 911 (or your local emergency number) right away.\n\n"
    "For non-emergency support, please contact your campus's public safety/police office or the Dean "
    "of Students office directly — they can connect you with the right resources."
)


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
            logger.info("BM25 enabled (override-aware) (RRF_K=%d, BM25_CANDIDATES=%d)", RRF_K, BM25_CANDIDATES)
        else:
            logger.info("BM25 disabled (override-aware)")

        # ----------------------------
        # Reranker settings (override-aware)
        # ----------------------------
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

    # ----------------------------
    # Public API
    # ----------------------------
    def ask(self, question: str, k: int = 4, history: Optional[List[Dict[str, str]]] = None):
        """
        HyDE -> hybrid retrieval (dense + BM25) -> RRF fusion
             -> (optional CE rerank) -> grounded answer.

        `history` is a list of {"question": str, "answer": str} prior turns
        (most recent last) used for conversational continuity — it is NOT
        used to change what gets retrieved, only how the final answer is
        composed. If the latest message doesn't look like a policy question
        (a greeting, "thanks", "ok", etc.), retrieval is skipped entirely and
        a plain conversational reply is returned instead (empty cites).

        Returns:
            answer: str
            expanded_query (HyDE text): str, "" if retrieval was skipped
            cites: List[{
                "doc_id": str,
                "text": str,           # preview
                "score": float,        # retrieval score (fused if hybrid)
                "sim": float,          # alias of score for backward compat
                "rerank_score": float | None  # cross-encoder score if reranker is on
            }]  (empty if retrieval was skipped)
        """
        if self._is_safety_concern(question):
            logger.info("route=safety")
            return SAFETY_RESPONSE, "", []

        hist_block = self._format_history(history)
        if self._looks_conversational(question):
            logger.info("route=conversational")
            answer = generate(CONVERSATIONAL_PROMPT.format(history=hist_block, q=question), temperature=0.4)
            return answer, "", []

        logger.info("route=rag")
        hyde_text, cites, src_block = self._retrieve(question, k)
        answer = generate(ANSWER_PROMPT.format(history=hist_block, q=question, sources=src_block), temperature=0.2)
        return answer, hyde_text, cites

    def ask_stream(self, question: str, k: int = 4, history: Optional[List[Dict[str, str]]] = None):
        """
        Same as ask(), but the final answer is streamed instead of returned whole.
        HyDE + retrieval + rerank still run synchronously first (they're fast —
        the LLM generation calls are what dominate latency, see README).

        Returns:
            expanded_query: str
            cites: List[dict]  (same shape as ask())
            token_iter: Iterator[str]  — caller must consume this to get the answer
        """
        if self._is_safety_concern(question):
            logger.info("route=safety")
            return "", [], iter([SAFETY_RESPONSE])

        hist_block = self._format_history(history)
        if self._looks_conversational(question):
            logger.info("route=conversational")
            token_iter = generate_stream(CONVERSATIONAL_PROMPT.format(history=hist_block, q=question), temperature=0.4)
            return "", [], token_iter

        logger.info("route=rag")

        hyde_text, cites, src_block = self._retrieve(question, k)
        token_iter = generate_stream(
            ANSWER_PROMPT.format(history=hist_block, q=question, sources=src_block), temperature=0.2
        )
        return hyde_text, cites, token_iter

    # ----------------------------
    # Internal helpers
    # ----------------------------
    @staticmethod
    def _is_safety_concern(text: str) -> bool:
        """Keyword heuristic, checked before anything else — see SAFETY_RESPONSE above."""
        t = text.lower()
        return any(kw in t for kw in SAFETY_KEYWORDS)

    @staticmethod
    def _looks_conversational(text: str) -> bool:
        """
        Cheap heuristic, not NLU: short messages with no question mark are
        treated as chit-chat (greetings, "ok", "thanks") rather than policy
        questions, so they skip retrieval entirely. Intentionally simple —
        see README for the tradeoff.
        """
        text = text.strip()
        if not text:
            return True
        if "?" in text:
            return False
        return len(text.split()) <= 3

    @staticmethod
    def _format_history(history: Optional[List[Dict[str, str]]]) -> str:
        if not history:
            return ""
        lines = []
        for turn in history[-MAX_HISTORY_TURNS:]:
            lines.append(f"User: {turn['question']}\nAssistant: {turn['answer']}")
        return "Conversation so far:\n" + "\n".join(lines) + "\n"

    def _retrieve(self, question: str, k: int = 4):
        """
        HyDE -> hybrid retrieval (dense + BM25) -> RRF fusion -> (optional CE rerank).
        Shared by ask() and ask_stream() — everything except the final answer
        generation call, which is the only step that differs between them.

        Returns: (hyde_text, cites, src_block)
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
            logger.info("fused_top3: %s", [(c[0], round(float(c[2]), 3)) for c in candidates[:3]])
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
                    [(c[0], round(float(c[2]), 3), round(float(c[3]), 3) if len(c) >= 4 else None) for c in pool[:3]],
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

        # 8) Package citations (safe floats; expose both fused score and rerank_score)
        cites = []
        for item in topk:
            doc_id, txt = item[0], item[1]
            score = self._safe_float(item[2]) if len(item) >= 3 else 0.0
            rerank_score = self._safe_float(item[3]) if len(item) >= 4 else None
            cites.append(
                {
                    "doc_id": doc_id,
                    "text": txt[:350],
                    "score": score,  # retrieval (fused) score
                    "sim": score,  # alias for backward compatibility
                    "rerank_score": rerank_score,
                }
            )

        return hyde_text, cites, src_block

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
