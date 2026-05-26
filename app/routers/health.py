from __future__ import annotations

from fastapi import APIRouter, Request

from app.schema import HealthResponse, ReadinessResponse

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live", response_model=HealthResponse)
def live() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/ready", response_model=ReadinessResponse)
def ready(request: Request) -> ReadinessResponse:
    vector_store = request.app.state.vector_store
    index_loaded = vector_store.is_loaded
    return ReadinessResponse(
        status="ready" if index_loaded else "not_ready",
        index_loaded=index_loaded,
        chunk_count=vector_store.chunk_count,
        message="Search index is loaded" if index_loaded else "Search index is not built yet. Run POST /ingest.",
    )
