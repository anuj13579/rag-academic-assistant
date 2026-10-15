from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config import settings

RRF_K = 60
CANDIDATES = 20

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

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        if self.bm25 is None:
            return []

        n = min(CANDIDATES, len(self.bm25_docs))
        qvec = self.embedder.embed_query(query)
        dense = self.collection.query(query_embeddings=[qvec], n_results=n)

        bm25_scores = self.bm25.get_scores(query.split())
        bm25_idx = np.argsort(bm25_scores)[::-1][:n]

        scores: Dict[str, float] = {}
        docs_map: Dict[str, Dict] = {}

        for rank, (did, doc, meta) in enumerate(
            zip(dense["ids"][0], dense["documents"][0], dense["metadatas"][0])
        ):
            scores[did] = scores.get(did, 0) + 1 / (RRF_K + rank)
            docs_map[did] = {"text": doc, "metadata": meta}

        for rank, idx in enumerate(bm25_idx):
            c = self.bm25_docs[idx]
            scores[c["id"]] = scores.get(c["id"], 0) + 1 / (RRF_K + rank)
            docs_map.setdefault(c["id"], {"text": c["text"], "metadata": c["metadata"]})

        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:CANDIDATES]
        candidates = [docs_map[did] for did, _ in fused]

        ce_scores = self.reranker.predict([[query, c["text"]] for c in candidates])
        ranked = sorted(zip(candidates, ce_scores), key=lambda x: x[1], reverse=True)

        return [
            {"text": d["text"], "metadata": d["metadata"], "score": float(s)}
            for d, s in ranked[:top_k]
        ]

    def documents(self) -> List[Dict]:
        counts: Dict[str, int] = {}
        for d in self.bm25_docs:
            name = d["metadata"].get("doc_name", "?")
            counts[name] = counts.get(name, 0) + 1
        return [{"name": k, "chunks": v} for k, v in sorted(counts.items())]
