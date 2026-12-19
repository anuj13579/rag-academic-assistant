from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config import settings

RRF_K = 60
CANDIDATES = 20
MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")

_reranker: Optional[CrossEncoder] = None


def get_reranker() -> CrossEncoder:
    # One shared model instead of loading a copy per collection.
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.RERANKER_MODEL)
    return _reranker


class HybridRetriever:
    """Dense (Chroma) + sparse (BM25) retrieval, fused with RRF, then cross-encoder reranked."""

    def __init__(self, chroma_collection, embedder):
        self.collection = chroma_collection
        self.embedder = embedder
        self.reranker = get_reranker()
        self.bm25 = None
        self.bm25_docs: List[Dict] = []

    def index_documents(self, chunks: List[Dict]):
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed_texts(texts)

        # upsert so re-uploading the same PDF doesn't fail on duplicate ids
        self.collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[c["metadata"] for c in chunks],
        )
        self.load_bm25()

    def load_bm25(self) -> int:
        """Rebuild the BM25 index from everything stored in the collection."""
        result = self.collection.get(include=["documents", "metadatas"])
        self.bm25_docs = [
            {"id": cid, "text": doc, "metadata": meta}
            for cid, doc, meta in zip(
                result["ids"], result["documents"], result["metadatas"]
            )
        ]
        self.bm25 = (
            BM25Okapi([d["text"].split() for d in self.bm25_docs])
            if self.bm25_docs
            else None
        )
        return len(self.bm25_docs)

    def retrieve(self, query: str, top_k: int = 5, mode: str = "hybrid_rerank") -> List[Dict]:
        """Return the top_k chunks for a query.

        mode selects the pipeline stage, so the evaluation can compare them:
          dense          embedding search only
          bm25           keyword search only
          hybrid         dense + BM25 fused with RRF
          hybrid_rerank  hybrid, then cross-encoder rerank (what /query uses)
        """
        if mode not in MODES:
            raise ValueError(f"Unknown retrieval mode '{mode}'. Use one of {MODES}")
        if self.bm25 is None:
            return []

        n = min(max(CANDIDATES, top_k), len(self.bm25_docs))
        if mode == "dense":
            ranked = self._dense(query, n)
        elif mode == "bm25":
            ranked = self._sparse(query, n)
        else:
            ranked = self._rrf(self._dense(query, n), self._sparse(query, n))
            if mode == "hybrid_rerank":
                ranked = self._rerank(query, ranked)

        return [
            {"id": d["id"], "text": d["text"], "metadata": d["metadata"], "score": float(d["score"])}
            for d in ranked[:top_k]
        ]

    def _dense(self, query: str, n: int) -> List[Dict]:
        res = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)], n_results=n
        )
        return [
            {"id": i, "text": doc, "metadata": meta, "score": 1 - dist}
            for i, doc, meta, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]

    def _sparse(self, query: str, n: int) -> List[Dict]:
        scores = self.bm25.get_scores(query.split())
        return [
            {**self.bm25_docs[i], "score": float(scores[i])}
            for i in np.argsort(scores)[::-1][:n]
        ]

    @staticmethod
    def _rrf(*rankings: List[Dict]) -> List[Dict]:
        scores: Dict[str, float] = {}
        docs: Dict[str, Dict] = {}
        for ranking in rankings:
            for rank, d in enumerate(ranking):
                scores[d["id"]] = scores.get(d["id"], 0) + 1 / (RRF_K + rank)
                docs.setdefault(d["id"], d)
        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:CANDIDATES]
        return [{**docs[i], "score": s} for i, s in fused]

    def _rerank(self, query: str, candidates: List[Dict]) -> List[Dict]:
        if not candidates:
            return []
        ce_scores = self.reranker.predict([[query, c["text"]] for c in candidates])
        ranked = sorted(zip(candidates, ce_scores), key=lambda x: x[1], reverse=True)
        return [{**c, "score": float(s)} for c, s in ranked]

    def documents(self) -> List[Dict]:
        counts: Dict[str, int] = {}
        for d in self.bm25_docs:
            name = d["metadata"].get("doc_name", "?")
            counts[name] = counts.get(name, 0) + 1
        return [{"name": k, "chunks": v} for k, v in sorted(counts.items())]
