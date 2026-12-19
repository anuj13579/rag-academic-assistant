"""LLM-as-judge steps: split an answer into atomic claims, then check each
claim against the retrieved chunks.

The checker never sees which chunk the answer cited. It only says which chunks
support each claim, and the harness compares that with the citations itself.
That keeps the judge from simply agreeing with the generator's citations.
"""

from typing import Dict, List

from eval.common import JudgeLLM, context_label

EXTRACT_SYSTEM = """You split an assistant's answer into atomic factual claims for fact-checking.
Respond with JSON only."""

EXTRACT_USER = """QUESTION:
{question}

ANSWER, split into numbered sentences (citations removed):
{sentences}

Task:
1. For each sentence, list the atomic factual claims it makes. An atomic claim is one
   self-contained fact; resolve pronouns and references so it reads on its own.
2. Skip text that makes no factual claim: headings, transitions, restating the question,
   and statements that the documents lack information.
3. Set "abstained" to true only if the answer as a whole declines to answer because the
   documents do not contain the information.

Return JSON: {{"abstained": false, "claims": [{{"sentence": 1, "claim": "..."}}]}}"""

VERIFY_SYSTEM = """You are a strict fact-checker. Judge claims ONLY against the source chunks given.
Ignore your own knowledge: a claim that is true in the real world but not stated in the
sources is NOT supported. Respond with JSON only."""

VERIFY_USER = """SOURCE CHUNKS:
{chunks}

CLAIMS:
{claims}

For each claim decide:
- "support": "full" if the sources state or directly entail every part of the claim;
  "partial" if they support some of it but the claim adds, overstates or changes details
  (numbers, scope, causality); "none" if no source supports it or a source contradicts it.
- "chunks": the ids of EVERY chunk that supports the claim (e.g. ["C2", "C4"]); empty if none.
- "reason": one short sentence.

Return JSON: {{"verdicts": [{{"claim": 1, "support": "full", "chunks": ["C1"], "reason": "..."}}]}}"""

ANSWERABLE_USER = """QUESTION:
{question}

SOURCE CHUNKS:
{chunks}

Can the question be answered, fully or in substantial part, from these chunks alone?
Return JSON: {{"answerable": true, "reason": "..."}}"""


def format_chunks(sources: List[Dict]) -> str:
    return "\n\n".join(
        f"[C{i}] {context_label(s['metadata'])}\n{s['text']}" for i, s in enumerate(sources, 1)
    )


def extract_claims(judge: JudgeLLM, question: str, sentences: List[str]) -> Dict:
    numbered = "\n".join(f"S{i}. {s}" for i, s in enumerate(sentences, 1)) or "(empty)"
    out = judge.ask(EXTRACT_SYSTEM, EXTRACT_USER.format(question=question, sentences=numbered))
    claims = []
    for c in out.get("claims") or []:
        try:
            idx = int(str(c.get("sentence", "")).lstrip("Ss"))
        except ValueError:
            continue
        text = str(c.get("claim", "")).strip()
        if text and 1 <= idx <= len(sentences):
            claims.append({"sentence": idx, "claim": text})
    return {"abstained": bool(out.get("abstained")), "claims": claims}


def verify_claims(judge: JudgeLLM, claims: List[str], sources: List[Dict]) -> List[Dict]:
    """One verdict per claim, in order: {support, chunks (0-based source indexes), reason}."""
    if not claims:
        return []
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1))
    out = judge.ask(
        VERIFY_SYSTEM,
        VERIFY_USER.format(chunks=format_chunks(sources), claims=numbered),
        max_tokens=4000,
    )
    by_claim = {}
    for v in out.get("verdicts") or []:
        try:
            by_claim[int(v.get("claim"))] = v
        except (TypeError, ValueError):
            continue

    verdicts = []
    for i in range(1, len(claims) + 1):
        v = by_claim.get(i)
        if v is None:
            verdicts.append({"support": "error", "chunks": [], "reason": "judge returned no verdict"})
            continue
        support = str(v.get("support", "")).lower()
        idxs = []
        for cid in v.get("chunks") or []:
            digits = "".join(ch for ch in str(cid) if ch.isdigit())
            if digits and 1 <= int(digits) <= len(sources):
                idxs.append(int(digits) - 1)
        verdicts.append({
            "support": support if support in ("full", "partial", "none") else "error",
            "chunks": sorted(set(idxs)),
            "reason": str(v.get("reason", "")),
        })
    return verdicts


def is_answerable(judge: JudgeLLM, question: str, sources: List[Dict]) -> bool:
    out = judge.ask(VERIFY_SYSTEM, ANSWERABLE_USER.format(question=question, chunks=format_chunks(sources)))
    return bool(out.get("answerable"))
