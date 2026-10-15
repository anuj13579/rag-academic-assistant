from typing import List

from sentence_transformers import SentenceTransformer

from config import settings

# bge models retrieve better when queries carry this instruction prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self):
        self.model_name = settings.EMBEDDING_MODEL
        self.model = SentenceTransformer(self.model_name)
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> List[float]:
        return self.embed_texts([self.query_prefix + query])[0]
