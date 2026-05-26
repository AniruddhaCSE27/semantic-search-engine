from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ServiceInfo(BaseModel):
    name: str
    version: str
    environment: str
    docs_url: Optional[str]


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    index_loaded: bool
    chunk_count: int
    message: str


class IngestResponse(BaseModel):
    status: Literal["success"]
    document_count: int
    chunk_count: int
    index_path: str
    metadata_path: str


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["How do vector indexes support semantic retrieval?"])
    top_k: Optional[int] = Field(default=None, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("query must not be empty")
        return normalized


class SearchMatch(BaseModel):
    chunk_id: str
    source: str
    text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    top_k: int
    matches: List[SearchMatch]
