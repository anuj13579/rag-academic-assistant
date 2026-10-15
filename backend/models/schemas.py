from typing import List

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    collection: str
    top_k: int = Field(default=5, ge=1, le=20)


class SourceChunk(BaseModel):
    text: str
    metadata: dict
    score: float


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]


class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    collection: str


class CollectionInfo(BaseModel):
    collections: List[str]


class DocumentInfo(BaseModel):
    name: str
    chunks: int


class CollectionDocuments(BaseModel):
    collection: str
    documents: List[DocumentInfo]


class HealthResponse(BaseModel):
    status: str
    collections: List[str]
    llm_configured: bool


class DeleteResponse(BaseModel):
    status: str
    collection: str
