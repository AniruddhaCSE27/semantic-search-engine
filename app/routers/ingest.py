from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request, status

from app.schema import IngestResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["ingestion"])


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: Request) -> IngestResponse:
    settings = request.app.state.settings
    ingestion_service = request.app.state.ingestion_service
    try:
        result = ingestion_service.ingest_folder(settings.data_dir)
        return IngestResponse(
            status="success",
            document_count=result["document_count"],
            chunk_count=result["chunk_count"],
            index_path=settings.faiss_index_path.as_posix(),
            metadata_path=settings.metadata_path.as_posix(),
        )
    except FileNotFoundError as exc:
        logger.warning("Ingestion failed because data folder is missing", exc_info=exc)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("Ingestion failed validation", exc_info=exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected ingestion failure")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to ingest documents") from exc
