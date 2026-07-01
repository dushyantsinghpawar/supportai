# scripts/eval_threeway.py
"""
Three-way evaluator: dense vs hybrid vs hybrid+CE.
Usage:
  python -u -m scripts.eval_threeway data/qa_eval.csv
"""

import sys
import pathlib
import traceback
import time
import csv
from typing import List, Tuple, Dict, Any

# --- Make repo root importable ---
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ingest import load_texts, chunk_text  # noqa: E402
from app.rag_pipeline import RAGPipeline  # noqa: E402

K = 4


def log(msg: str):
    print(msg, flush=True)


def build_corpus() -> List[Tuple[str, str]]:
    out = []
    for doc_id, text in load_texts():
        for i, chunk in enumerate(chunk_text(text)):
            out.append((f"{doc_id}#chunk{i+1}", chunk))
    return out


def load_rows(csv_path: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(
                {
                    "question": row.get("question", "").strip(),
                    "gold_doc": row.get("gold_doc", "").strip(),
                    "gold_phrase": row.get("gold_phrase", "").strip(),
                }
            )
    return rows


def run_variant(tag: str, pipe: RAGPipeline, rows: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    results = []
    for idx, row in enumerate(rows, 1):
        q = row["question"]
        ans, expanded, cites = pipe.ask(q, k=K)
        doc_ids = [c["doc_id"] for c in cites]
        results.append(
            {
                "variant": tag,
                "question": q,
                "doc_ids": doc_ids,
                "answer": ans,
            }
        )
        if idx % 5 == 0 or idx == len(rows):
            log(f"[{tag}] processed {idx}/{len(rows)}")
    return results


def mrr_at_k(doc_ids: List[str], gold_substr: str) -> float:
    if not gold_substr:
        return 1.0
    g = gold_substr.lower()
    for i, d in enumerate(doc_ids, start=1):
        if g in d.lower():
            return 1.0 / i
    return 0.0


def score(results: List[Dict[str, Any]], rows: List[Dict[str, str]]) -> Dict[str, Dict[str, float]]:
    idx = {(r["variant"], r["question"]): r for r in results}
    metrics: Dict[str, Dict[str, float]] = {}
    variants = sorted(set(r["variant"] for r in results))
    for v in variants:
        total = len(rows)
        doc_hit = 0
        phrase_hit = 0
        mrr_sum = 0.0
        for row in rows:
            r = idx[(v, row["question"])]
            doc_ids = r["doc_ids"]
            gold_doc = row["gold_doc"].lower()
            gold_phrase = row["gold_phrase"].lower()
            hit = (not gold_doc) or any(gold_doc in d.lower() for d in doc_ids)
            doc_hit += 1 if hit else 0
            mrr_sum += mrr_at_k(doc_ids, gold_doc)
            phrase_hit += 1 if ((not gold_phrase) or (gold_phrase in r["answer"].lower())) else 0
        metrics[v] = {
            f"doc_hit@{K}": (doc_hit / total) if total else 0.0,
            f"mrr@{K}": (mrr_sum / total) if total else 0.0,
            "phrase_hit": (phrase_hit / total) if total else 0.0,
            "n": float(total),
        }
    return metrics


def main():
    try:
        import argparse

        ap = argparse.ArgumentParser()
        ap.add_argument("csv_path")
        args = ap.parse_args()

        log(f"Eval threeway starting… csv={args.csv_path}")
        rows = load_rows(args.csv_path)
        log(f"Loaded {len(rows)} rows")
        if not rows:
            log("No rows found (check CSV headers: question,gold_doc,gold_phrase)")
            return

        corpus = build_corpus()
        log(f"Built corpus with {len(corpus)} chunks")

        # Variants (override-aware):
        dense = RAGPipeline(corpus, use_bm25=False, use_reranker=False)
        hybrid = RAGPipeline(corpus, use_bm25=True, use_reranker=False)
        hybrid_ce = RAGPipeline(corpus, use_bm25=True, use_reranker=True)

        log("Running dense…")
        res_dense = run_variant("dense", dense, rows)
        log("Running hybrid…")
        res_hybrid = run_variant("hybrid", hybrid, rows)
        log("Running hybrid+ce…")
        res_hybrid_ce = run_variant("hybrid+ce", hybrid_ce, rows)

        res_all = res_dense + res_hybrid + res_hybrid_ce
        m = score(res_all, rows)

        out_dir = ROOT / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        out_csv = out_dir / f"eval_threeway_{ts}.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["variant", "question", "doc_ids", "answer"])
            for r in res_all:
                w.writerow([r["variant"], r["question"], "|".join(r["doc_ids"]), r["answer"]])

        log(f"Wrote: {out_csv}\n")
        log("Summary:")
        for v in ["dense", "hybrid", "hybrid+ce"]:
            if v in m:
                stats = m[v]
                doc_hit, mrr, phrase_hit = stats[f"doc_hit@{K}"], stats[f"mrr@{K}"], stats["phrase_hit"]
                summary = f"  {v:9s}  n={int(stats['n']):3d}  doc_hit@{K}={doc_hit:.3f}"
                summary += f"  mrr@{K}={mrr:.3f}  phrase_hit={phrase_hit:.3f}"
                log(summary)

    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
