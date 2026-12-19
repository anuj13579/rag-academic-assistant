"""Shared helpers for the evaluation harness: text matching, citation parsing,
sentence splitting and a JSON-mode LLM client used as the judge."""

import json
import os
import re
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Optional, Set

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

EVAL_DIR = os.path.join(BACKEND_DIR, "eval")


# ---------------------------------------------------------------- chunk keys

def norm_doc(name: str) -> str:
    """Document names compare case-insensitively and with or without '.pdf'."""
    name = name.strip().strip("\"'").lower()
    return name[:-4] if name.endswith(".pdf") else name


def chunk_key(doc_name: str, chunk_index) -> str:
    return f"{norm_doc(doc_name)}#{int(chunk_index)}"


def meta_key(metadata: Dict) -> str:
    return chunk_key(metadata.get("doc_name", "?"), metadata.get("chunk_index", -1))


def context_label(metadata: Dict) -> str:
    """The label the generator sees for a chunk (same format as llm_client)."""
    return f"[{metadata.get('doc_name', '?')}, Chunk {metadata.get('chunk_index', '?')}]"


# ------------------------------------------------------------ text matching

def normalize_text(text: str) -> str:
    """Lowercase, undo PDF line-break hyphenation, keep only letters and digits."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"[^\w]+", " ", text.lower())
    return " ".join(text.split())


def trigrams(words: List[str]) -> Set[tuple]:
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


def evidence_overlap(evidence_norm: str, chunk_norm: str, chunk_grams: Optional[Set] = None) -> float:
    """1.0 if the evidence occurs verbatim in the chunk, otherwise the share of the
    evidence's word trigrams found in the chunk (handles quotes split by chunking)."""
    if evidence_norm and evidence_norm in chunk_norm:
        return 1.0
    ev = evidence_norm.split()
    if len(ev) < 3:
        return 0.0
    grams = trigrams(ev)
    if chunk_grams is None:
        chunk_grams = trigrams(chunk_norm.split())
    return len(grams & chunk_grams) / len(grams)


# ------------------------------------------------------------- citations

# Same pattern as frontend/src/lib/citations.js: only these render as pills.
STRICT_CITATION = re.compile(r"\[([^[\]]+?),\s*Chunk\s*(\d+)\]", re.I)
# Any bracket that mentions a chunk, to also catch malformed citations such as
# "[paper.pdf, Chunk 3; paper.pdf, Chunk 5]" or "[paper.pdf, Chunks 3, 5]".
ANY_CITATION = re.compile(r"\[([^[\]]*?\bchunks?\b[^[\]]*?)\]", re.I)
_CHUNK_NUMS = re.compile(r"\bchunks?\s*((?:\d+\s*(?:,|and|&|-|–)?\s*)+)", re.I)


@dataclass
class Citation:
    raw: str
    doc: str
    chunk: int
    strict: bool  # written in the exact "[Doc, Chunk N]" form the UI understands

    @property
    def key(self) -> str:
        return chunk_key(self.doc, self.chunk)


def parse_citations(text: str) -> List[Citation]:
    out: List[Citation] = []
    for m in ANY_CITATION.finditer(text):
        raw = m.group(0)
        strict = STRICT_CITATION.fullmatch(raw)
        # The frontend regex also "matches" "[a.pdf, Chunk 3; a.pdf, Chunk 5]" as one
        # citation to doc "a.pdf, Chunk 3; a.pdf", which renders a broken pill.
        if strict and not re.search(r";|\bchunk\b", strict.group(1), re.I):
            out.append(Citation(raw, strict.group(1).strip(), int(strict.group(2)), True))
            continue
        last_doc = ""
        for segment in re.split(r";", m.group(1)):
            head = re.split(r"\bchunks?\b", segment, flags=re.I)[0]
            doc = head.strip(" ,:") or last_doc
            last_doc = doc
            for nums in _CHUNK_NUMS.finditer(segment):
                for n in re.findall(r"\d+", nums.group(1)):
                    out.append(Citation(raw, doc, int(n), False))
    return out


def strip_citations(text: str) -> str:
    return " ".join(ANY_CITATION.sub("", text).split())


# ------------------------------------------------------------- sentences

# Candidate break: whitespace before something that can start a sentence (never
# "[", so a citation stays with the sentence it follows).
_BREAK_BEFORE = re.compile(r"\s+(?=[A-Z0-9\"'(*])")
_ENDS_SENTENCE = re.compile(r"[.!?][\"')”’]*$")
_ENDS_CITATION = re.compile(r"\[[^[\]]*?\bchunks?\b[^[\]]*?\]$", re.I)


def _split_line(line: str) -> List[str]:
    """Break after sentence punctuation or after a citation, but not after other
    brackets such as "[full match] (all elements...)"."""
    parts, start = [], 0
    for m in _BREAK_BEFORE.finditer(line):
        before = line[start:m.start()]
        if _ENDS_SENTENCE.search(before) or _ENDS_CITATION.search(before):
            parts.append(before)
            start = m.end()
    parts.append(line[start:])
    return parts


def split_sentences(answer: str) -> List[str]:
    """Split an answer into sentences, keeping a trailing citation with the
    sentence it follows ("Claim. [Doc, Chunk 3]" stays one unit)."""
    units: List[str] = []
    for line in answer.splitlines():
        line = line.strip()
        if not line:
            continue
        for part in _split_line(line):
            part = part.strip()
            if not part:
                continue
            only_citations = not re.sub(r"[\s.,;:()*-]", "", strip_citations(part))
            if only_citations and units:
                units[-1] = f"{units[-1]} {part}"
            else:
                units.append(part)
    return units


# ------------------------------------------------------------- judge LLM

def parse_json(text: str) -> Dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


class JudgeLLM:
    """OpenAI-compatible chat model returning JSON. Defaults to the app's own
    DeepSeek settings; point EVAL_JUDGE_* at a different model to avoid the
    generator grading itself."""

    def __init__(self):
        from openai import OpenAI

        from config import settings

        self.model = os.getenv("EVAL_JUDGE_MODEL") or settings.DEEPSEEK_MODEL
        api_key = os.getenv("EVAL_JUDGE_API_KEY") or settings.DEEPSEEK_API_KEY
        base_url = os.getenv("EVAL_JUDGE_BASE_URL") or settings.DEEPSEEK_BASE_URL
        if not api_key:
            raise SystemExit("No judge API key: set DEEPSEEK_API_KEY or EVAL_JUDGE_API_KEY in backend/.env")
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def ask(self, system: str, user: str, retries: int = 3, max_tokens: int = 2000) -> Dict:
        last: Exception = RuntimeError("no attempt")
        for attempt in range(retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                return parse_json(resp.choices[0].message.content or "")
            except Exception as e:  # network errors, rate limits, bad JSON
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Judge call failed after {retries} attempts: {last}")


# ------------------------------------------------------------------ io

def read_jsonl(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[Dict]):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_collection_chunks(collection: str) -> List[Dict]:
    """Every chunk stored in a Chroma collection, in document order."""
    from retrieval.chroma_client import ChromaClient

    client = ChromaClient()
    if collection not in client.list_collections():
        raise SystemExit(
            f"Collection '{collection}' not found. Available: {client.list_collections()}"
        )
    res = client.get_collection(collection).get(include=["documents", "metadatas"])
    chunks = [
        {
            "key": meta_key(meta),
            "doc_name": meta.get("doc_name", "?"),
            "chunk_index": int(meta.get("chunk_index", -1)),
            "text": doc,
            "norm": normalize_text(doc),
        }
        for doc, meta in zip(res["documents"], res["metadatas"])
    ]
    chunks.sort(key=lambda c: (c["doc_name"], c["chunk_index"]))
    for c in chunks:
        c["grams"] = trigrams(c["norm"].split())
    return chunks


def to_dict(obj) -> Dict:
    return asdict(obj)
