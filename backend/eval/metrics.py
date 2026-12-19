"""Metric definitions. Pure functions over plain data so they are easy to test."""

import math
from statistics import mean
from typing import Dict, List, Optional, Sequence

# ------------------------------------------------------------ retrieval


def retrieval_scores(ranked: Sequence[str], gold_sets: Sequence[Sequence[str]], ks: Sequence[int]) -> Dict[str, float]:
    """Scores for one question.

    ranked     chunk keys in the order the retriever returned them
    gold_sets  one set per evidence quote: the chunks that contain it
               (overlapping chunks can hold the same quote, so a set can
               have more than one key)
    """
    relevant = {k for s in gold_sets for k in s}
    first = next((i for i, k in enumerate(ranked) if k in relevant), None)
    out = {"mrr": 0.0 if first is None else 1.0 / (first + 1)}
    for k in ks:
        top = ranked[:k]
        top_set = set(top)
        out[f"hit@{k}"] = float(bool(top_set & relevant))
        # Evidence recall: share of the quotes needed that appear somewhere in top-k.
        out[f"recall@{k}"] = sum(bool(top_set & set(s)) for s in gold_sets) / len(gold_sets)
        dcg = sum(1 / math.log2(i + 2) for i, key in enumerate(top) if key in relevant)
        idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return out


def average(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    return {key: mean(r[key] for r in rows) for key in rows[0]}


# ------------------------------------------------ citations and claims

SUPPORT_LEVELS = ("full", "partial", "none")


def ratio(num: float, den: float) -> Optional[float]:
    return num / den if den else None


def generation_summary(records: List[Dict]) -> Dict[str, Optional[float]]:
    """Aggregate per-question generation records (see run.py: evaluate_answer).

    Each record has: answerable, abstained, retrieved_gold (bool or None),
    cites_gold (bool or None), citations [{valid, strict, ui_resolvable}],
    claims [{support, cited, citation_correct}].
    """
    answered = [r for r in records if not r["abstained"]]
    all_claims = [c for r in answered for c in r["claims"]]
    # Claims the judge failed to return a verdict for are left out of the rates.
    claims = [c for c in all_claims if c["support"] in SUPPORT_LEVELS]
    citations = [c for r in answered for c in r["citations"]]
    cited_claims = [c for c in claims if c["cited"]]
    valid_cits = [c for c in citations if c["valid"]]

    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    gold_retrieved = [r for r in answerable if r["retrieved_gold"] and not r["abstained"]]

    s = {
        "questions": len(records),
        "answered": len(answered),
        "claims": len(claims),
        "unjudged_claims": len(all_claims) - len(claims),
        "citations": len(citations),
        # ---- citation correctness
        # Claims that carry at least one citation (the prompt requires all of them to).
        "citation_coverage": ratio(len(cited_claims), len(claims)),
        # Citations that point at a chunk the model was actually given.
        "citation_validity": ratio(len(valid_cits), len(citations)),
        # Citations in the exact "[Doc, Chunk N]" form the UI turns into a working pill.
        "citation_ui_resolvable": ratio(sum(c["ui_resolvable"] for c in citations), len(citations)),
        # Cited claims where a cited chunk really supports the claim.
        "citation_accuracy": ratio(sum(c["citation_correct"] for c in cited_claims), len(cited_claims)),
        # Answers that cite a gold chunk, when a gold chunk was in the context.
        "gold_citation_rate": ratio(sum(bool(r["cites_gold"]) for r in gold_retrieved), len(gold_retrieved)),
        # ---- unsupported claims
        "supported_claim_rate": ratio(sum(c["support"] == "full" for c in claims), len(claims)),
        "partially_supported_rate": ratio(sum(c["support"] == "partial" for c in claims), len(claims)),
        "unsupported_claim_rate": ratio(sum(c["support"] == "none" for c in claims), len(claims)),
        "answers_with_unsupported": ratio(
            sum(any(c["support"] == "none" for c in r["claims"]) for r in answered), len(answered)
        ),
        # ---- abstention
        # Unanswerable questions where the model correctly said the documents lack the answer.
        "correct_abstention_rate": ratio(sum(r["abstained"] for r in unanswerable), len(unanswerable)),
        # Answerable questions with the evidence retrieved, where the model still refused.
        "false_abstention_rate": ratio(
            sum(r["abstained"] for r in answerable if r["retrieved_gold"]),
            sum(bool(r["retrieved_gold"]) for r in answerable),
        ),
    }
    return s
