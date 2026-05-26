from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request, status

from app.schema import SearchMatch, SearchRequest, SearchResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
def search(payload: SearchRequest, request: Request) -> SearchResponse:
    settings = request.app.state.settings
    search_service = request.app.state.search_service
    top_k = payload.top_k or settings.default_top_k

    try:
        matches = search_service.search(payload.query, top_k)
        return SearchResponse(
            query=payload.query,
            top_k=top_k,
            matches=[SearchMatch(**match) for match in matches],
        )
    except RuntimeError as exc:
        logger.warning("Search attempted without a loaded index", exc_info=exc)
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("Invalid search request", exc_info=exc)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected search failure")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to execute search") from exc
