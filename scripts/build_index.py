from __future__ import annotations

import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.embeddings import EmbeddingService
from app.faiss_store import FaissVectorStore
from app.ingestion import IngestionService
from app.utils import configure_logging


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger(__name__)

    vector_store = FaissVectorStore(settings.faiss_index_path, settings.metadata_path)
    embedding_service = EmbeddingService(settings.embedding_model_name)
    ingestion_service = IngestionService(
        embedding_service=embedding_service,
        vector_store=vector_store,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    result = ingestion_service.ingest_folder(settings.data_dir)
    logger.info("Index build complete", extra=result)
    print(
        f"Built index from {result['document_count']} documents "
        f"with {result['chunk_count']} chunks at {settings.faiss_index_path}"
    )


if __name__ == "__main__":
    main()
