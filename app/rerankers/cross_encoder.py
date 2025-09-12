# app/rerankers/cross_encoder.py
from typing import List, Tuple
import logging
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger("uvicorn.error")

class CrossEncoderReranker:
    """
    Cross-encoder reranker.
    Returns tuples (doc_id, text, sim, rerank_score) sorted by rerank_score desc.
    Works with 1-logit (regression) or 2-logit (binary) heads.
    """
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        max_length: int = 256,
        batch_size: int = 8,
    ):
        # Small guard for macOS OpenMP weirdness; matches Makefile env caps
        try:
            torch.set_num_threads(1)
        except Exception:
            pass

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.max_length = max_length
        self.batch_size = batch_size
        logger.info("CrossEncoderReranker loaded: %s on %s", model_name, self.device)

    @torch.no_grad()
    def _score_batch(self, query: str, passages: List[str]) -> List[float]:
        enc = self.tokenizer(
            [query] * len(passages),
            passages,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(**enc).logits  # shape (B, C) or (B, 1)
        # Robust scalar per row
        if logits.ndim == 1:
            s = logits
        elif logits.shape[1] == 1:
            s = logits[:, 0]          # regression head
        elif logits.shape[1] == 2:
            s = logits[:, 1]          # positive class
        else:
            s = logits.mean(dim=-1)   # fallback
        return s.detach().cpu().float().tolist()

    def score(self, query: str, passages: List[str]) -> List[float]:
        out: List[float] = []
        for i in range(0, len(passages), self.batch_size):
            batch = passages[i:i + self.batch_size]
            out.extend(self._score_batch(query, batch))
        return out

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[str, str, float]],
        top_k: int = 10,
    ) -> List[Tuple[str, str, float, float]]:
        if not candidates:
            return []

        texts = [t for _, t, _ in candidates]
        sims  = [float(s) for _, _, s in candidates]
        ce_scores = self.score(query, texts)

        # Debug: log a quick view of scores flowing through
        if ce_scores:
            sample = [round(float(x), 3) for x in ce_scores[:min(3, len(ce_scores))]]
            logger.info("CE scores (first %d): %s", len(sample), sample)
        else:
            logger.info("CE scores empty for query: %s", query)

        n = min(len(candidates), len(ce_scores))
        out: List[Tuple[str, str, float, float]] = []
        for i in range(n):
            did, txt, sim = candidates[i]
            out.append((did, txt, float(sim), float(ce_scores[i])))

        # Sort by rerank_score desc, break ties with original sim
        out.sort(key=lambda x: (x[3], x[2]), reverse=True)
        return out[:top_k]
