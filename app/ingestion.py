from __future__ import annotations

import logging
from pathlib import Path

from app.embeddings import EmbeddingService
from app.faiss_store import FaissVectorStore

logger = logging.getLogger(__name__)


def split_text(text: str, chunk_size: int = 420, overlap: int = 80) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        window = cleaned[start:end]
        if end < len(cleaned):
            split_at = max(window.rfind(". "), window.rfind(" "), window.rfind("\n"))
            if split_at > chunk_size * 0.55:
                end = start + split_at + 1
                window = cleaned[start:end]
        chunks.append(window.strip())
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return [chunk for chunk in chunks if chunk]


def load_text_documents(data_dir: Path) -> list[tuple[str, str]]:
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {data_dir}")

    documents: list[tuple[str, str]] = []
    for path in sorted(data_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append((path.name, text))
    if not documents:
        raise ValueError(f"No non-empty .txt documents found in {data_dir}")
    return documents


class IngestionService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: FaissVectorStore,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest_folder(self, data_dir: Path) -> dict[str, int]:
        logger.info("Starting document ingestion", extra={"data_dir": str(data_dir)})
        documents = load_text_documents(data_dir)

        metadata: list[dict[str, str]] = []
        chunk_texts: list[str] = []
        for source, text in documents:
            chunks = split_text(text, chunk_size=self.chunk_size, overlap=self.chunk_overlap)
            for position, chunk in enumerate(chunks):
                chunk_id = f"{Path(source).stem}-{position:04d}"
                chunk_texts.append(chunk)
                metadata.append({"chunk_id": chunk_id, "source": source, "text": chunk})

        if not chunk_texts:
            raise ValueError("Documents were loaded but produced no chunks")

        embeddings = self.embedding_service.encode(chunk_texts)
        self.vector_store.build(embeddings, metadata)
        logger.info(
            "Completed document ingestion",
            extra={"document_count": len(documents), "chunk_count": len(chunk_texts)},
        )
        return {"document_count": len(documents), "chunk_count": len(chunk_texts)}
