from typing import List, Tuple
from .vectorstore import VectorStore
from .llm import generate

HYDE_PROMPT = """You are creating a short hypothetical answer to improve search recall.
Question: {q}
Write 3–4 concise sentences that a correct answer might contain. Avoid citations.
"""

ANSWER_PROMPT = """You are SupportAI. Answer the user's question using ONLY the provided sources.
- Cite with [doc_id] after each claim (e.g., [academic_policies.txt#chunk1]).
- If unsure from sources, say what’s missing.

Question:
{q}

Top sources (doc_id :: text):
{sources}

Write a clear, 5–8 sentence answer with inline citations.
"""

class RAGPipeline:
    def __init__(self, base_docs: List[Tuple[str, str]]):
        self.vs = VectorStore()
        self.vs.add_documents(base_docs)
        self.vs.build()

    def ask(self, question: str, k=4):
        # 1) HyDE expansion
        hyde_text = generate(HYDE_PROMPT.format(q=question), temperature=0.2)

        # 2) Retrieve with expanded text for recall
        hits = self.vs.search(hyde_text, k=max(8, k*2))

        # 3) Build compact context for the answer composer
        topk = hits[:k]
        src_block = "\n".join(
            "- {} :: {}".format(doc_id, (text[:600]).replace("\n", " "))
            for (doc_id, text, _) in topk
        )

        # 4) Compose grounded answer with citations
        answer = generate(ANSWER_PROMPT.format(q=question, sources=src_block), temperature=0.2)

        cites = [{"doc_id": did, "text": txt[:350], "score": float(score)} for (did, txt, score) in topk]
        return answer, hyde_text, cites