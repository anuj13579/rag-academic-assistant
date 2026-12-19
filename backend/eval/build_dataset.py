"""Draft a benchmark from an indexed collection, for a person to review.

    cd backend
    python -m eval.build_dataset --collection paper-4 --questions 25 --unanswerable 5

For each sampled chunk the LLM writes one question, a short answer and a
verbatim evidence quote. A question is kept only if its quote really occurs in
the chunk. Unanswerable questions are kept only if the judge finds no answer
in the top 10 retrieved chunks.

Every row is written with "reviewed": false. Read the file, fix or delete weak
questions, add your own, then set "reviewed": true. Questions written from a
single chunk by an LLM are easier than real user questions, so hand-written
ones make the benchmark more honest.
"""

import argparse
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.common import (  # noqa: E402
    EVAL_DIR,
    JudgeLLM,
    evidence_overlap,
    load_collection_chunks,
    normalize_text,
    write_jsonl,
)
from eval.judge import is_answerable  # noqa: E402

STYLES = [
    "a specific factual detail",
    "a number or quantitative result",
    "a reason or mechanism (why / how)",
    "a definition or how a method works",
    "a comparison between two things",
]

QUESTION_SYSTEM = """You write evaluation questions for a question-answering system over academic documents.
Respond with JSON only."""

QUESTION_USER = """DOCUMENT: {doc}
PASSAGE:
{text}

Write ONE question a reader of this document might ask that this passage answers.
Rules:
- Self-contained: it must make sense without seeing the passage. Never say "this passage" or "the text".
- Paraphrase: do not copy distinctive phrases from the passage into the question.
- Answerable from this passage alone, with a short, specific answer.
- Prefer a question about {style}.

Also give:
- "answer": the answer in one sentence.
- "evidence": an EXACT verbatim quote from the passage (copy the characters exactly,
  one or two sentences, at most 300 characters) that supports the answer.

If the passage has no substantive content (references, author lists, figure residue,
table fragments), return {{"skip": true}}.

Return JSON: {{"question": "...", "answer": "...", "evidence": "..."}}"""

UNANSWERABLE_USER = """DOCUMENT: {doc}
OPENING OF THE DOCUMENT:
{text}

Write {n} questions that a reader of this document might plausibly ask, that are on its
topic, but that the document very likely does NOT answer (details outside its scope,
other systems, future results, specifics it would not report). Keep them specific and natural.

Return JSON: {{"questions": ["...", "..."]}}"""


def is_reference_chunk(text: str) -> bool:
    years = len(re.findall(r"\b(19|20)\d{2}\b", text))
    markers = len(re.findall(r"arxiv|doi|proceedings|conference|journal|et al\.", text, re.I))
    return years + markers >= 8


def eligible_chunks(chunks):
    """Skip short chunks and everything after a document's References heading."""
    out, refs_started = [], set()
    for c in chunks:
        if re.search(r"^\s*(references|bibliography)\s*$", c["text"], re.I | re.M):
            refs_started.add(c["doc_name"])
        if c["doc_name"] in refs_started or len(c["text"]) < 300 or is_reference_chunk(c["text"]):
            continue
        out.append(c)
    return out


def main():
    p = argparse.ArgumentParser(description="Draft a benchmark for a collection.")
    p.add_argument("--collection", required=True)
    p.add_argument("--questions", type=int, default=25, help="Answerable questions to draft")
    p.add_argument("--unanswerable", type=int, default=5, help="Unanswerable questions to draft")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", help="Output JSONL (default: eval/datasets/<collection>.jsonl)")
    p.add_argument("--force", action="store_true", help="Overwrite an existing file")
    args = p.parse_args()

    out = args.out or os.path.join(EVAL_DIR, "datasets", f"{args.collection}.jsonl")
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"{out} exists; pass --force to overwrite it (it may hold reviewed questions)")

    judge = JudgeLLM()
    chunks = load_collection_chunks(args.collection)
    pool = eligible_chunks(chunks)
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    print(f"{len(chunks)} chunks, {len(pool)} eligible for questions")

    rows = []
    for c in pool:
        if len(rows) >= args.questions:
            break
        style = STYLES[len(rows) % len(STYLES)]
        try:
            r = judge.ask(QUESTION_SYSTEM, QUESTION_USER.format(doc=c["doc_name"], text=c["text"], style=style))
        except RuntimeError as e:
            print(f"  skip chunk {c['chunk_index']}: {e}")
            continue
        if r.get("skip") or not r.get("question") or not r.get("evidence"):
            continue
        # Keep only quotes that are really in the chunk (LLMs paraphrase "verbatim" quotes).
        if evidence_overlap(normalize_text(r["evidence"]), c["norm"], c["grams"]) < 0.9:
            print(f"  drop (evidence not verbatim): {r['question']}")
            continue
        rows.append({
            "id": f"q{len(rows) + 1:03d}",
            "question": r["question"].strip(),
            "answerable": True,
            "evidence": [r["evidence"].strip()],
            "gold_chunks": [{"doc_name": c["doc_name"], "chunk_index": c["chunk_index"]}],
            "reference_answer": str(r.get("answer", "")).strip(),
            "source": "llm-draft",
            "reviewed": False,
        })
        print(f"  {rows[-1]['id']}: {rows[-1]['question']}")

    if args.unanswerable:
        from embeddings.embedder import Embedder
        from retrieval.chroma_client import ChromaClient
        from retrieval.hybrid_retriever import HybridRetriever

        retriever = HybridRetriever(ChromaClient().get_collection(args.collection), Embedder())
        retriever.load_bm25()
        docs = sorted({c["doc_name"] for c in chunks})
        kept = 0
        for doc in docs:
            want = -(-args.unanswerable // len(docs))  # spread across documents
            opening = "\n".join(c["text"] for c in chunks if c["doc_name"] == doc)[:3000]
            r = judge.ask(QUESTION_SYSTEM, UNANSWERABLE_USER.format(doc=doc, text=opening, n=want * 2))
            for qtext in r.get("questions") or []:
                if kept >= args.unanswerable or want <= 0:
                    break
                if is_answerable(judge, qtext, retriever.retrieve(qtext, 10)):
                    print(f"  drop (answerable after all): {qtext}")
                    continue
                kept += 1
                want -= 1
                rows.append({
                    "id": f"u{kept:03d}",
                    "question": qtext.strip(),
                    "answerable": False,
                    "evidence": [],
                    "reference_answer": "The documents do not contain this.",
                    "source": "llm-draft",
                    "reviewed": False,
                })
                print(f"  {rows[-1]['id']}: {qtext}")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_jsonl(out, rows)
    n_ans = sum(r["answerable"] for r in rows)
    print(f"\nWrote {len(rows)} questions ({n_ans} answerable, {len(rows) - n_ans} unanswerable) to {out}")
    print("Review them, then set \"reviewed\": true on the ones you keep.")


if __name__ == "__main__":
    main()
