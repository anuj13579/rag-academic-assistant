import os
import sys
from contextlib import asynccontextmanager
from typing import Dict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from embeddings.embedder import Embedder
from generation.llm_client import LLMClient
from ingestion.pdf_processor import PDFProcessor
from models.schemas import (
    CollectionDocuments,
    CollectionInfo,
    DeleteResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from retrieval.chroma_client import ChromaClient, is_valid_collection_name
from retrieval.hybrid_retriever import HybridRetriever

embedder = Embedder()
chroma = ChromaClient()
llm = LLMClient()
retrievers: Dict[str, HybridRetriever] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Rebuild BM25 indexes from persisted Chroma data so restarts keep working.
    try:
        for name in chroma.list_collections():
            r = HybridRetriever(chroma.get_collection(name), embedder)
            if r.load_bm25():
                retrievers[name] = r
    except Exception as e:
        print(f"Startup warning: {e}")
    if not llm.configured:
        print("Warning: DEEPSEEK_API_KEY is not set — /query will fail. See backend/.env.example")
    yield


app = FastAPI(
    title="RAG Academic Assistant",
    description="PDF ingestion with hybrid retrieval and citation-based answers",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_retriever(name: str) -> HybridRetriever:
    r = retrievers.get(name)
    if not r:
        raise HTTPException(404, f"Collection '{name}' not found. Upload a PDF first.")
    return r


@app.get("/", include_in_schema=False)
def root():
    return {
        "message": "RAG Academic Assistant API is running. Open the web app at http://localhost:5173",
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "ok",
        "collections": list(retrievers.keys()),
        "llm_configured": llm.configured,
    }


@app.post("/ingest", response_model=IngestResponse)
async def ingest(collection: str, file: UploadFile = File(...)):
    if not is_valid_collection_name(collection):
        raise HTTPException(
            400,
            "Collection name must be 3-63 characters using letters, numbers, '.', '_' or '-', "
            "and start/end with a letter or number",
        )
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files accepted")

    pdf_bytes = await file.read()
    processor = PDFProcessor()

    try:
        pages = processor.extract_text(pdf_bytes)
    except Exception:
        raise HTTPException(400, "Could not open PDF — the file may be corrupt")

    if not pages or not any(p["text"].strip() for p in pages):
        raise HTTPException(400, "PDF appears to be empty or unreadable")

    chunks = processor.chunk_document(pages, file.filename)
    if not chunks:
        raise HTTPException(400, "Could not extract text from PDF")

    r = retrievers.get(collection) or HybridRetriever(
        chroma.get_collection(collection), embedder
    )
    await run_in_threadpool(r.index_documents, chunks)
    retrievers[collection] = r

    return {"status": "success", "chunks_indexed": len(chunks), "collection": collection}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    r = _get_retriever(req.collection)
    sources = r.retrieve(req.question, req.top_k)

    if not sources:
        return {
            "answer": "The provided documents do not contain relevant information about this topic.",
            "sources": [],
        }

    if not llm.configured:
        raise HTTPException(503, "DEEPSEEK_API_KEY is not set on the server (backend/.env)")

    try:
        answer = llm.generate(req.question, sources)
    except Exception as e:
        raise HTTPException(502, f"DeepSeek request failed: {e}")

    return {
        "answer": answer,
        "sources": [
            {
                "text": s["text"][:300] + ("..." if len(s["text"]) > 300 else ""),
                "metadata": s["metadata"],
                "score": s["score"],
            }
            for s in sources
        ],
    }


@app.get("/collections", response_model=CollectionInfo)
def list_collections():
    return {"collections": chroma.list_collections()}


@app.get("/collection/{name}/documents", response_model=CollectionDocuments)
def collection_documents(name: str):
    return {"collection": name, "documents": _get_retriever(name).documents()}


@app.delete("/collection/{name}", response_model=DeleteResponse)
def delete_collection(name: str):
    chroma.delete_collection(name)
    retrievers.pop(name, None)
    return {"status": "deleted", "collection": name}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
