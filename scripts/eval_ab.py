"""
A/B evaluator for dense-only vs. rerank (hybrid retrieval stays as per .env).
Usage:
  python scripts/eval_ab.py data/qa_eval.csv

CSV format (header required):
question, gold_doc, gold_phrase
- gold_doc: substring that should appear in at least one returned doc_id (optional)
- gold_phrase: substring expected to appear in the answer text (optional)

Writes results to out/eval_results_<timestamp>.csv and prints a summary.
"""

import csv
import time
import pathlib
from typing import List, Tuple, Dict, Any

from app.ingest import load_texts, chunk_text
from app.rag_pipeline import RAGPipeline  # uses current .env for BM25 etc.

K = 4  # top-k to evaluate


def build_corpus() -> List[Tuple[str, str]]:
    out = []
    for doc_id, text in load_texts():
        for i, chunk in enumerate(chunk_text(text)):
            out.append((f"{doc_id}#chunk{i+1}", chunk))
    return out


def load_rows(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        rows = []
        for row in r:
            rows.append(
                {
                    "question": row.get("question", "").strip(),
                    "gold_doc": row.get("gold_doc", "").strip(),
                    "gold_phrase": row.get("gold_phrase", "").strip(),
                }
            )
        return rows


def run_pipe(pipe: RAGPipeline, rows: List[Dict[str, str]], tag: str) -> List[Dict[str, Any]]:
    results = []
    for row in rows:
        q = row["question"]
        ans, expanded, cites = pipe.ask(q, k=K)
        doc_ids = [c["doc_id"] for c in cites]
        results.append(
            {
                "variant": tag,
                "question": q,
                "doc_ids": "|".join(doc_ids),
                "answer": ans,
                "expanded_query": expanded,
                "cites_json": str(cites),
            }
        )
    return results


def score(results: List[Dict[str, Any]], rows: List[Dict[str, str]]) -> Dict[str, Any]:
    # index by (variant, question)
    idx = {(r["variant"], r["question"]): r for r in results}
    metrics = {}
    variants = sorted(set(r["variant"] for r in results))
    for v in variants:
        total = len(rows)
        doc_hit = 0
        phrase_hit = 0
        for row in rows:
            r = idx[(v, row["question"])]
            doc_ids = r["doc_ids"].split("|") if r["doc_ids"] else []
            gold_doc = row["gold_doc"].lower()
            gold_phrase = row["gold_phrase"].lower()
            # doc hit: any retrieved doc_id contains the substring
            this_doc = (not gold_doc) or any(gold_doc in d.lower() for d in doc_ids)
            # phrase hit: answer contains substring
            this_phrase = (not gold_phrase) or (gold_phrase in r["answer"].lower())
            doc_hit += 1 if this_doc else 0
            phrase_hit += 1 if this_phrase else 0
        metrics[v] = {
            "n": total,
            f"doc_hit@{K}": doc_hit / total if total else 0.0,
            "phrase_hit": phrase_hit / total if total else 0.0,
        }
    return metrics


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    args = ap.parse_args()

    rows = load_rows(args.csv_path)
    corpus = build_corpus()

    # Build two pipelines (BM25 settings come from your .env in both):
    dense = RAGPipeline(corpus, use_reranker=False)
    rerank = RAGPipeline(corpus, use_reranker=True)

    res_dense = run_pipe(dense, rows, tag="dense")
    res_rerank = run_pipe(rerank, rows, tag="rerank")

    all_res = res_dense + res_rerank
    m = score(all_res, rows)

    out_dir = pathlib.Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_csv = out_dir / f"eval_results_{ts}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "question", "doc_ids", "answer"])
        for r in all_res:
            w.writerow([r["variant"], r["question"], r["doc_ids"], r["answer"]])

    print("Wrote:", out_csv)
    print("\nSummary:")
    for v, stats in m.items():
        doc_hit = stats[f"doc_hit@{K}"]
        phrase_hit = stats["phrase_hit"]
        print(f"  {v:6s}  n={stats['n']:3d}  doc_hit@{K}={doc_hit:.3f}  phrase_hit={phrase_hit:.3f}")


if __name__ == "__main__":
    main()
