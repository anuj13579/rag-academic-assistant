"""Benchmark file format and gold-chunk resolution.

A benchmark is a JSONL file, one question per line:

  {
    "id": "q001",
    "question": "How much does the Custom architecture cut generator token usage?",
    "answerable": true,
    "evidence": ["reduces generator token usage by 21-65% compared to Hierarchical"],
    "gold_chunks": [{"doc_name": "paper-4.pdf", "chunk_index": 2}],
    "reference_answer": "By 21-65% compared with Hierarchical and Supervisor.",
    "reviewed": false
  }

"evidence" holds verbatim quotes from the documents. Relevant chunks are found
by matching those quotes against the collection, so the benchmark stays valid
if the chunk size or overlap changes. "gold_chunks" is used only for questions
without evidence. Questions with "answerable": false test abstention and have
no evidence.
"""

from dataclasses import dataclass, field
from typing import Dict, List

from eval.common import chunk_key, evidence_overlap, normalize_text, read_jsonl

# Share of an evidence quote's word trigrams a chunk must contain to count as
# holding it. Below 1.0 so quotes cut by a chunk boundary still match.
MATCH_THRESHOLD = 0.6


@dataclass
class Question:
    id: str
    question: str
    answerable: bool = True
    evidence: List[str] = field(default_factory=list)
    gold_chunks: List[Dict] = field(default_factory=list)
    reference_answer: str = ""
    reviewed: bool = False
    # Filled by resolve_gold: for each evidence quote, the chunk keys holding it.
    gold_sets: List[List[str]] = field(default_factory=list)

    @property
    def gold_keys(self) -> List[str]:
        return sorted({k for s in self.gold_sets for k in s})

    @property
    def has_gold(self) -> bool:
        return bool(self.gold_sets) and all(self.gold_sets)


def load_dataset(path: str) -> List[Question]:
    questions = []
    seen = set()
    for i, row in enumerate(read_jsonl(path), 1):
        if not row.get("question"):
            raise ValueError(f"{path}:{i}: missing 'question'")
        qid = str(row.get("id") or f"line{i}")
        if qid in seen:
            raise ValueError(f"{path}:{i}: duplicate id '{qid}'")
        seen.add(qid)
        questions.append(
            Question(
                id=qid,
                question=row["question"],
                answerable=bool(row.get("answerable", True)),
                evidence=list(row.get("evidence") or []),
                gold_chunks=list(row.get("gold_chunks") or []),
                reference_answer=row.get("reference_answer", ""),
                reviewed=bool(row.get("reviewed", False)),
            )
        )
    return questions


def resolve_gold(questions: List[Question], chunks: List[Dict]) -> List[str]:
    """Fill gold_sets for each answerable question. Returns warnings for
    questions whose evidence could not be found in the collection."""
    existing = {c["key"] for c in chunks}
    warnings = []
    for q in questions:
        q.gold_sets = []
        if not q.answerable:
            continue
        if q.evidence:
            for ev in q.evidence:
                ev_norm = normalize_text(ev)
                hits = [
                    c["key"]
                    for c in chunks
                    if evidence_overlap(ev_norm, c["norm"], c["grams"]) >= MATCH_THRESHOLD
                ]
                q.gold_sets.append(hits)
                if not hits:
                    warnings.append(f"{q.id}: evidence not found in collection: {ev[:80]!r}")
        elif q.gold_chunks:
            keys = [chunk_key(g["doc_name"], g["chunk_index"]) for g in q.gold_chunks]
            missing = [k for k in keys if k not in existing]
            if missing:
                warnings.append(f"{q.id}: gold chunks not in collection: {missing}")
            q.gold_sets = [[k] for k in keys if k in existing]
        else:
            warnings.append(f"{q.id}: answerable but has no evidence or gold_chunks")
    return warnings
