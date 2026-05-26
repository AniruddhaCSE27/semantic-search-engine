from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.embeddings import EmbeddingService
from app.faiss_store import FaissVectorStore
from app.ingestion import IngestionService
from app.routers import health, ingest, search
from app.schema import ServiceInfo
from app.search import SearchService
from app.utils import configure_logging

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.settings = settings
    app.state.embedding_service = EmbeddingService(settings.embedding_model_name)
    app.state.vector_store = FaissVectorStore(settings.faiss_index_path, settings.metadata_path)
    app.state.vector_store.load()
    app.state.ingestion_service = IngestionService(
        app.state.embedding_service,
        app.state.vector_store,
        settings.chunk_size,
        settings.chunk_overlap,
    )
    app.state.search_service = SearchService(app.state.embedding_service, app.state.vector_store)
    logger.info("Application startup complete", extra={"app_name": settings.app_name, "version": settings.app_version})
    yield
    logger.info("Application shutdown complete")


docs_url = "/docs" if settings.environment.lower() in {"development", "dev", "local"} else None
redoc_url = "/redoc" if settings.environment.lower() in {"development", "dev", "local"} else None

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Embedding-based semantic document retrieval API using Sentence Transformers and FAISS.",
    docs_url=docs_url,
    redoc_url=redoc_url,
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(ingest.router)
app.include_router(search.router)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled application error", extra={"path": request.url.path})
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/", response_model=ServiceInfo, tags=["service"])
def root() -> ServiceInfo:
    return ServiceInfo(
        name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        docs_url=docs_url,
    )
