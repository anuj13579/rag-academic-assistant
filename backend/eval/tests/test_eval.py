"""Unit tests for the deterministic parts of the harness (no models, no API).

    cd backend
    python -m unittest discover -s eval/tests -t .
"""

import unittest

from eval.common import (
    chunk_key,
    evidence_overlap,
    normalize_text,
    parse_citations,
    split_sentences,
    strip_citations,
)
from eval.dataset import Question, resolve_gold
from eval.metrics import generation_summary, retrieval_scores


class TextMatching(unittest.TestCase):
    def test_normalize_joins_pdf_hyphenation(self):
        self.assertEqual(normalize_text("multi-\nagent  Systems, (LLM)!"), "multiagent systems llm")

    def test_verbatim_and_split_evidence(self):
        chunk = normalize_text("The Custom architecture reduces generator token usage by 21 to 65 percent.")
        self.assertEqual(evidence_overlap(normalize_text("reduces generator token usage"), chunk), 1.0)
        # Quote cut by a chunk boundary: only part of it is in this chunk.
        partial = normalize_text("reduces generator token usage by 21 to 65 percent compared with others today")
        self.assertTrue(0.4 < evidence_overlap(partial, chunk) < 1.0)

    def test_doc_names_compare_loosely(self):
        self.assertEqual(chunk_key("Paper-4.PDF", 3), chunk_key("paper-4", "3"))


class Citations(unittest.TestCase):
    def test_strict_citation(self):
        (c,) = parse_citations("Agents help. [paper-4.pdf, Chunk 12]")
        self.assertEqual((c.doc, c.chunk, c.strict), ("paper-4.pdf", 12, True))

    def test_malformed_citations_are_still_parsed(self):
        cits = parse_citations("X [paper-4.pdf, Chunk 3; paper-4.pdf, Chunk 5] and Y [a.pdf, Chunks 1, 2]")
        self.assertEqual([(c.doc, c.chunk) for c in cits],
                         [("paper-4.pdf", 3), ("paper-4.pdf", 5), ("a.pdf", 1), ("a.pdf", 2)])
        self.assertFalse(any(c.strict for c in cits))

    def test_plain_brackets_are_not_citations(self):
        self.assertEqual(parse_citations("See [1] and [Figure 2]."), [])

    def test_strip(self):
        self.assertEqual(strip_citations("A is B. [d.pdf, Chunk 1]"), "A is B.")


class Sentences(unittest.TestCase):
    def test_trailing_citation_stays_with_sentence(self):
        s = split_sentences("A is true. [d.pdf, Chunk 1] B is false. [d.pdf, Chunk 2]")
        self.assertEqual(s, ["A is true. [d.pdf, Chunk 1]", "B is false. [d.pdf, Chunk 2]"])

    def test_citation_without_period_and_non_citation_brackets(self):
        s = split_sentences('It labels [full match] (all present) or [fail] (absent) [d.pdf, Chunk 4][d.pdf, Chunk 5]. '
                            'It "quotes this." Then more [d.pdf, Chunk 6] Next one.')
        self.assertEqual(s, ["It labels [full match] (all present) or [fail] (absent) [d.pdf, Chunk 4][d.pdf, Chunk 5].",
                             'It "quotes this."', "Then more [d.pdf, Chunk 6]", "Next one."])

    def test_bullets_split_by_line(self):
        s = split_sentences("Summary:\n- First point [d.pdf, Chunk 1]\n- Second point")
        self.assertEqual(len(s), 3)


class RetrievalMetrics(unittest.TestCase):
    def test_scores(self):
        gold = [["d#5", "d#6"], ["d#9"]]  # two quotes; the first sits in two overlapping chunks
        s = retrieval_scores(["d#1", "d#6", "d#2", "d#9"], gold, ks=[1, 3, 5])
        self.assertEqual(s["mrr"], 0.5)
        self.assertEqual((s["hit@1"], s["hit@3"]), (0.0, 1.0))
        self.assertEqual((s["recall@3"], s["recall@5"]), (0.5, 1.0))
        self.assertTrue(0 < s["ndcg@5"] < 1)

    def test_miss(self):
        s = retrieval_scores(["d#1", "d#2"], [["d#9"]], ks=[1])
        self.assertEqual((s["mrr"], s["hit@1"], s["recall@1"], s["ndcg@1"]), (0.0, 0.0, 0.0, 0.0))


class GoldResolution(unittest.TestCase):
    def test_evidence_resolves_to_overlapping_chunks(self):
        texts = ["alpha beta gamma delta epsilon", "gamma delta epsilon zeta eta", "unrelated words here only"]
        chunks = []
        for i, t in enumerate(texts):
            norm = normalize_text(t)
            words = norm.split()
            chunks.append({"key": chunk_key("d", i), "norm": norm,
                           "grams": {tuple(words[j:j + 3]) for j in range(len(words) - 2)}})
        q = Question(id="q", question="?", evidence=["gamma delta epsilon"])
        self.assertEqual(resolve_gold([q], chunks), [])
        self.assertEqual(q.gold_keys, ["d#0", "d#1"])


def record(answerable=True, abstained=False, claims=(), citations=(), retrieved_gold=True, cites_gold=True):
    return {"answerable": answerable, "abstained": abstained, "claims": list(claims),
            "citations": list(citations), "retrieved_gold": retrieved_gold, "cites_gold": cites_gold}


def claim(support, cited=True, correct=True):
    return {"support": support, "cited": ["d#1"] if cited else [], "citation_correct": correct and cited}


def cit(valid=True, ui=True):
    return {"valid": valid, "ui_resolvable": ui, "strict": ui}


class GenerationSummary(unittest.TestCase):
    def test_rates(self):
        recs = [
            record(claims=[claim("full"), claim("none", correct=False)], citations=[cit(), cit(valid=False, ui=False)]),
            record(claims=[claim("partial", cited=False), claim("error")], citations=[cit()], cites_gold=False),
            record(answerable=False, abstained=True, retrieved_gold=None, cites_gold=None),
            record(answerable=False, claims=[claim("none", correct=False)], citations=[cit()],
                   retrieved_gold=None, cites_gold=None),
        ]
        s = generation_summary(recs)
        self.assertEqual((s["claims"], s["unjudged_claims"]), (4, 1))
        self.assertEqual(s["citation_coverage"], 3 / 4)
        self.assertEqual(s["citation_validity"], 3 / 4)
        self.assertEqual(s["citation_accuracy"], 1 / 3)
        self.assertEqual(s["unsupported_claim_rate"], 2 / 4)
        self.assertEqual(s["answers_with_unsupported"], 2 / 3)
        self.assertEqual(s["gold_citation_rate"], 1 / 2)
        self.assertEqual(s["correct_abstention_rate"], 1 / 2)
        self.assertEqual(s["false_abstention_rate"], 0.0)

    def test_empty(self):
        self.assertIsNone(generation_summary([])["unsupported_claim_rate"])


if __name__ == "__main__":
    unittest.main()
