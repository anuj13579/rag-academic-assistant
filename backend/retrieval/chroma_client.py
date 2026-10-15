import os
import re
from typing import List

import chromadb

from config import settings

# Chroma: 3-63 chars, alphanumeric start/end, only [a-zA-Z0-9._-] inside.
_VALID_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,61}[a-zA-Z0-9]$")


def is_valid_collection_name(name: str) -> bool:
    return bool(_VALID_NAME.match(name)) and ".." not in name


class ChromaClient:
    def __init__(self):
        os.makedirs(settings.CHROMA_DIR, exist_ok=True)
        self.client = chromadb.PersistentClient(path=settings.CHROMA_DIR)

    def get_collection(self, name: str):
        return self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )

    def list_collections(self) -> List[str]:
        # Older Chroma returns names, newer returns Collection objects.
        return [
            c if isinstance(c, str) else c.name for c in self.client.list_collections()
        ]

    def delete_collection(self, name: str):
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
