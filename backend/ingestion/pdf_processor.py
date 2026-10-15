import hashlib
from typing import Dict, List

import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter


class PDFProcessor:
    def __init__(self, chunk_size: int = 800, overlap: int = 150):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
        )

    def extract_text(self, pdf_bytes: bytes) -> List[Dict]:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = []
        for i, page in enumerate(doc):
            pages.append({"text": page.get_text(), "page": i + 1})
        doc.close()
        return pages

    def chunk_document(self, pages: List[Dict], doc_name: str) -> List[Dict]:
        full_text = "\n\n".join(p["text"] for p in pages)
        chunks = self.splitter.split_text(full_text)
        result = []
        for i, chunk in enumerate(chunks):
            chunk_id = hashlib.md5(f"{doc_name}_{i}_{chunk[:50]}".encode()).hexdigest()
            result.append(
                {
                    "id": chunk_id,
                    "text": chunk,
                    "metadata": {"doc_name": doc_name, "chunk_index": i},
                }
            )
        return result
