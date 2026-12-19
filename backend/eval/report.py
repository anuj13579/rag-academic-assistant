"""Console summary and markdown report for a benchmark run."""

from typing import Dict, List, Optional

# (key, label, description, higher_is_better)
CITATION_METRICS = [
    ("citation_coverage", "Citation coverage", "claims that carry a citation", True),
    ("citation_validity", "Citation validity", "citations pointing at a chunk the model was given", True),
    ("citation_accuracy", "Citation accuracy", "cited claims where a cited chunk supports the claim", True),
    ("citation_ui_resolvable", "UI-resolvable", "citations in the exact [Doc, Chunk N] form the UI links", True),
    ("gold_citation_rate", "Cites gold chunk", "answers citing the gold chunk, when it was retrieved", True),
]
CLAIM_METRICS = [
    ("supported_claim_rate", "Fully supported", "claims fully backed by the retrieved chunks", True),
    ("partially_supported_rate", "Partially supported", "claims that add or overstate details", False),
    ("unsupported_claim_rate", "Unsupported", "claims with no support in the retrieved chunks", False),
    ("answers_with_unsupported", "Answers w/ unsupported", "answers containing at least one unsupported claim", False),
]
ABSTENTION_METRICS = [
    ("correct_abstention_rate", "Correct abstention", "unanswerable questions the model declined", True),
    ("false_abstention_rate", "False abstention", "answerable questions (evidence retrieved) it declined", False),
]


def pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def retrieval_columns(summary: Dict) -> List[str]:
    ks = summary["config"]["ks"]
    top = summary["config"]["top_k"]
    at = top if top in ks else ks[-1]
    return [f"hit@{k}" for k in ks] + [f"recall@{at}", "mrr", f"ndcg@{at}"]


def print_report(summary: Dict):
    r = summary["retrieval"]
    print(f"\n=== Retrieval accuracy  ({r['n']} questions with gold evidence)")
    if r["modes"]:
        cols = retrieval_columns(summary)
        print(f"{'mode':<15}" + "".join(f"{c:>10}" for c in cols) + f"{'ms/query':>10}")
        for mode, m in r["modes"].items():
            print(f"{mode:<15}" + "".join(f"{m.get(c, 0):>10.3f}" for c in cols) + f"{m['ms_per_query']:>10.0f}")

    g = summary.get("generation")
    if not g:
        return
    print(f"\n=== Generation  ({g['questions']} questions, {g['answered']} answered, "
          f"{g['claims']} claims, {g['citations']} citations, {g['errors']} errors)")
    for title, rows in (("Citation correctness", CITATION_METRICS),
                        ("Unsupported claims", CLAIM_METRICS),
                        ("Abstention", ABSTENTION_METRICS)):
        print(f"\n{title}")
        for key, label, desc, _ in rows:
            print(f"  {label:<24}{pct(g.get(key)):>8}   {desc}")


def write_markdown(path: str, summary: Dict, retrieval_rows: List[Dict], records: List[Dict]):
    c = summary["config"]
    L = [
        f"# RAG evaluation: `{summary['collection']}`",
        "",
        f"{summary['timestamp']} · dataset `{summary['dataset']}` · {summary['questions']} questions "
        f"({summary['answerable']} answerable, {summary['unreviewed']} unreviewed drafts)",
        "",
        f"Generator `{c['generator']}` · judge `{c['judge']}` · embeddings `{c['embedding']}` · "
        f"reranker `{c['reranker']}` · top_k {c['top_k']}",
        "",
    ]

    r = summary["retrieval"]
    L += [f"## Retrieval accuracy ({r['n']} questions)", ""]
    if r["modes"]:
        cols = retrieval_columns(summary)
        L.append("| mode | " + " | ".join(cols) + " | ms/query |")
        L.append("|---" * (len(cols) + 2) + "|")
        for mode, m in r["modes"].items():
            L.append(f"| {mode} | " + " | ".join(f"{m.get(k, 0):.3f}" for k in cols) + f" | {m['ms_per_query']:.0f} |")
        L.append("")
        prod = "hybrid_rerank" if "hybrid_rerank" in r["modes"] else next(iter(r["modes"]))
        misses = [q for q in retrieval_rows
                  if (q[prod]["first_gold_rank"] or float("inf")) > c["top_k"]]
        if misses:
            L += [f"### Retrieval misses ({prod}: gold chunk not in top {c['top_k']})", ""]
            depth = c["ks"][-1]
            for q in misses:
                rank = q[prod]["first_gold_rank"] or f"> {depth}"
                L.append(f"- **{q['id']}** {q['question']}  \n  gold {', '.join(q['gold'])} · rank {rank}")
            L.append("")

    g = summary.get("generation")
    if g:
        L += ["## Generation", "",
              f"{g['questions']} questions · {g['answered']} answered · {g['claims']} claims · "
              f"{g['citations']} citations · {g['errors']} errors · {g['unjudged_claims']} unjudged claims", ""]
        for title, rows in (("Citation correctness", CITATION_METRICS),
                            ("Unsupported claims", CLAIM_METRICS),
                            ("Abstention", ABSTENTION_METRICS)):
            L += [f"### {title}", "", "| metric | value | meaning |", "|---|---|---|"]
            L += [f"| {label} | {pct(g.get(key))} | {desc} |" for key, label, desc, _ in rows]
            L.append("")

        ok = [rec for rec in records if "error" not in rec]
        unsupported = [(rec, cl) for rec in ok if not rec["abstained"]
                       for cl in rec["claims"] if cl["support"] == "none"]
        if unsupported:
            L += [f"### Unsupported claims ({len(unsupported)})", ""]
            for rec, cl in unsupported:
                L.append(f"- **{rec['id']}** {cl['claim']}  \n  _{cl['reason']}_")
            L.append("")

        miscited = [(rec, cl) for rec in ok if not rec["abstained"]
                    for cl in rec["claims"]
                    if cl["cited"] and not cl["citation_correct"] and cl["support"] != "none"]
        if miscited:
            L += [f"### Supported claims citing the wrong chunk ({len(miscited)})", ""]
            for rec, cl in miscited:
                L.append(f"- **{rec['id']}** {cl['claim']}  \n  cited {', '.join(cl['cited'])} · "
                         f"supported by {', '.join(cl['supporting']) or '-'}")
            L.append("")

        invalid = [(rec, ci) for rec in ok for ci in rec["citations"] if not ci["valid"]]
        if invalid:
            L += [f"### Citations to chunks not in the context ({len(invalid)})", ""]
            L += [f"- **{rec['id']}** `{ci['raw']}`" for rec, ci in invalid]
            L.append("")

        wrong_abstain = [rec for rec in ok if rec["answerable"] != (not rec["abstained"])]
        if wrong_abstain:
            L += ["### Abstention errors", ""]
            for rec in wrong_abstain:
                kind = "answered an unanswerable question" if not rec["answerable"] else "declined an answerable question"
                L.append(f"- **{rec['id']}** {kind}: {rec['question']}")
            L.append("")

        errors = [rec for rec in records if "error" in rec]
        if errors:
            L += ["### Errors", ""] + [f"- **{rec['id']}** {rec['error']}" for rec in errors] + [""]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
