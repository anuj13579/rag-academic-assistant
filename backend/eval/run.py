"""Run the benchmark against an indexed collection.

    cd backend
    python -m eval.run --collection paper-4
    python -m eval.run --collection paper-4 --skip-generation      # retrieval only, no API calls
    python -m eval.run --collection paper-4 --limit 5               # quick smoke test

Retrieval is measured for every mode in --modes. Generation is measured on the
same pipeline /query uses (hybrid_rerank, top --top-k chunks, DeepSeek), then
graded for citation correctness and unsupported claims by the judge model.
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List

# Allow "python eval/run.py" as well as "python -m eval.run".
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval import judge as J  # noqa: E402
from eval.common import (  # noqa: E402
    EVAL_DIR,
    JudgeLLM,
    load_collection_chunks,
    meta_key,
    parse_citations,
    split_sentences,
    strip_citations,
    write_jsonl,
)
from eval.dataset import Question, load_dataset, resolve_gold  # noqa: E402
from eval.metrics import average, generation_summary, retrieval_scores  # noqa: E402
from eval.report import print_report, write_markdown  # noqa: E402

# Same fallback text main.py returns when retrieval finds nothing.
NO_SOURCES_ANSWER = "The provided documents do not contain relevant information about this topic."
ABSTAIN_RE = re.compile(
    r"(do|does)\s+not\s+contain|no\s+information|not\s+(mentioned|provided|covered|addressed|stated)",
    re.I,
)


# ---------------------------------------------------------------- retrieval

def run_retrieval(retriever, questions: List[Question], modes: List[str], ks: List[int]) -> Dict:
    gold_qs = [q for q in questions if q.answerable and q.has_gold]
    depth = max(ks)
    summary, per_question = {}, {q.id: {"id": q.id, "question": q.question, "gold": q.gold_keys} for q in gold_qs}
    for mode in modes:
        rows, t0 = [], time.perf_counter()
        for q in gold_qs:
            ranked = [meta_key(r["metadata"]) for r in retriever.retrieve(q.question, depth, mode)]
            scores = retrieval_scores(ranked, q.gold_sets, ks)
            rows.append(scores)
            first = next((i + 1 for i, k in enumerate(ranked) if k in set(q.gold_keys)), None)
            per_question[q.id][mode] = {"first_gold_rank": first, "ranked": ranked}
        elapsed = time.perf_counter() - t0
        summary[mode] = {**average(rows), "ms_per_query": 1000 * elapsed / max(len(gold_qs), 1)}
        print(f"  {mode:<14} done ({len(gold_qs)} questions)")
    return {"n": len(gold_qs), "depth": depth, "modes": summary, "per_question": list(per_question.values())}


# --------------------------------------------------------------- generation

def evaluate_answer(q: Question, sources: List[Dict], answer: str, judge: JudgeLLM) -> Dict:
    """Grade one answer. Produces the record shape metrics.generation_summary expects."""
    ctx_keys = [meta_key(s["metadata"]) for s in sources]
    exact = {(s["metadata"].get("doc_name"), int(s["metadata"].get("chunk_index", -1))) for s in sources}
    gold = set(q.gold_keys)

    sentences = split_sentences(answer)
    sentence_cits = [parse_citations(s) for s in sentences]
    citations = [c for cits in sentence_cits for c in cits]
    citation_rows = [
        {
            "raw": c.raw,
            "doc": c.doc,
            "chunk": c.chunk,
            "strict": c.strict,
            "valid": c.key in ctx_keys,
            "ui_resolvable": c.strict and (c.doc, c.chunk) in exact,
        }
        for c in citations
    ]

    extracted = J.extract_claims(judge, q.question, [strip_citations(s) for s in sentences])
    verdicts = J.verify_claims(judge, [c["claim"] for c in extracted["claims"]], sources)
    claims = []
    for c, v in zip(extracted["claims"], verdicts):
        cited = sorted({x.key for x in sentence_cits[c["sentence"] - 1]})
        supporting = [ctx_keys[i] for i in v["chunks"]]
        claims.append({
            "sentence": c["sentence"],
            "claim": c["claim"],
            "cited": cited,
            "support": v["support"],
            "supporting": supporting,
            "citation_correct": bool(set(cited) & set(supporting)),
            "reason": v["reason"],
        })

    abstained = extracted["abstained"] or (not claims and bool(ABSTAIN_RE.search(answer)))
    valid_cited = {c.key for c in citations if c.key in ctx_keys}
    return {
        "id": q.id,
        "question": q.question,
        "answerable": q.answerable,
        "reference_answer": q.reference_answer,
        "gold": sorted(gold),
        "context": ctx_keys,
        "answer": answer,
        "abstained": abstained,
        "retrieved_gold": bool(gold & set(ctx_keys)) if q.has_gold else None,
        "cites_gold": bool(gold & valid_cited) if q.has_gold else None,
        "citations": citation_rows,
        "claims": claims,
    }


def run_generation(retriever, questions: List[Question], top_k: int, workers: int) -> List[Dict]:
    from generation.llm_client import LLMClient

    llm = LLMClient()
    if not llm.configured:
        raise SystemExit("DEEPSEEK_API_KEY is not set in backend/.env; use --skip-generation for retrieval only")
    judge = JudgeLLM()

    # Retrieval runs on this thread (the models are not shared across threads);
    # only the API calls run in parallel.
    jobs = [(q, retriever.retrieve(q.question, top_k)) for q in questions]

    def work(q: Question, sources: List[Dict]) -> Dict:
        try:
            answer = llm.generate(q.question, sources) if sources else NO_SOURCES_ANSWER
            return evaluate_answer(q, sources, answer, judge)
        except Exception as e:
            return {"id": q.id, "question": q.question, "error": str(e)}

    records, done = [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, q, s) for q, s in jobs]
        for f in as_completed(futures):
            records.append(f.result())
            done += 1
            print(f"\r  generated and judged {done}/{len(jobs)}", end="", flush=True)
    print()
    order = {q.id: i for i, q in enumerate(questions)}
    return sorted(records, key=lambda r: order[r["id"]])


# --------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="Benchmark retrieval, citations and unsupported claims.")
    p.add_argument("--collection", required=True, help="Chroma collection to evaluate")
    p.add_argument("--dataset", help="Benchmark JSONL (default: eval/datasets/<collection>.jsonl)")
    p.add_argument("--modes", default="dense,bm25,hybrid,hybrid_rerank", help="Retrieval modes to compare")
    p.add_argument("--ks", default="1,3,5,10", help="Cut-offs for retrieval metrics")
    p.add_argument("--top-k", type=int, default=5, help="Chunks given to the generator (UI default: 5)")
    p.add_argument("--skip-generation", action="store_true", help="Only run the retrieval benchmark")
    p.add_argument("--only-reviewed", action="store_true", help="Use only questions marked reviewed")
    p.add_argument("--limit", type=int, help="Use only the first N questions")
    p.add_argument("--workers", type=int, default=4, help="Parallel API calls")
    p.add_argument("--out", default=os.path.join(EVAL_DIR, "results"), help="Results folder")
    args = p.parse_args()

    dataset = args.dataset or os.path.join(EVAL_DIR, "datasets", f"{args.collection}.jsonl")
    if not os.path.exists(dataset):
        raise SystemExit(
            f"No benchmark at {dataset}. Create one with:\n"
            f"  python -m eval.build_dataset --collection {args.collection}"
        )
    questions = load_dataset(dataset)
    if args.only_reviewed:
        questions = [q for q in questions if q.reviewed]
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        raise SystemExit("No questions to evaluate.")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    ks = sorted({int(k) for k in args.ks.split(",")})

    print(f"Loading collection '{args.collection}'...")
    chunks = load_collection_chunks(args.collection)
    for w in resolve_gold(questions, chunks):
        print(f"  warning: {w}")
    unreviewed = sum(not q.reviewed for q in questions)
    if unreviewed:
        print(f"  note: {unreviewed}/{len(questions)} questions are unreviewed drafts")

    from embeddings.embedder import Embedder
    from retrieval.chroma_client import ChromaClient
    from retrieval.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever(ChromaClient().get_collection(args.collection), Embedder())
    retriever.load_bm25()

    print("Retrieval benchmark")
    retrieval = run_retrieval(retriever, questions, modes, ks)

    records: List[Dict] = []
    generation = None
    if not args.skip_generation:
        print(f"Generation benchmark (hybrid_rerank, top_k={args.top_k})")
        records = run_generation(retriever, questions, args.top_k, args.workers)
        ok = [r for r in records if "error" not in r]
        generation = generation_summary(ok)
        generation["errors"] = len(records) - len(ok)

    from config import settings

    summary = {
        "collection": args.collection,
        "dataset": os.path.relpath(dataset, EVAL_DIR),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "questions": len(questions),
        "answerable": sum(q.answerable for q in questions),
        "unreviewed": unreviewed,
        "config": {
            "top_k": args.top_k,
            "ks": ks,
            "generator": settings.DEEPSEEK_MODEL,
            "judge": os.getenv("EVAL_JUDGE_MODEL") or settings.DEEPSEEK_MODEL,
            "embedding": settings.EMBEDDING_MODEL,
            "reranker": settings.RERANKER_MODEL,
        },
        "retrieval": {"n": retrieval["n"], "modes": retrieval["modes"]},
        "generation": generation,
    }

    run_dir = os.path.join(args.out, f"{args.collection}-{datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    write_jsonl(os.path.join(run_dir, "retrieval.jsonl"), retrieval["per_question"])
    if records:
        write_jsonl(os.path.join(run_dir, "generation.jsonl"), records)
    write_markdown(os.path.join(run_dir, "report.md"), summary, retrieval["per_question"], records)

    print_report(summary)
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
