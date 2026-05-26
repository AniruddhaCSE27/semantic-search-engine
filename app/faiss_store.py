from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from app.utils import ensure_parent_dir, read_json, write_json

logger = logging.getLogger(__name__)


class FaissVectorStore:
    """Persistent FAISS index with sidecar JSON metadata."""

    def __init__(self, index_path: Path, metadata_path: Path) -> None:
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index: Any | None = None
        self.metadata: list[dict[str, Any]] = []
        self._lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self.index is not None and len(self.metadata) > 0

    @property
    def chunk_count(self) -> int:
        return len(self.metadata)

    def load(self) -> bool:
        with self._lock:
            if not self.index_path.exists() or self.index_path.stat().st_size == 0:
                logger.info("FAISS index file does not exist yet", extra={"path": str(self.index_path)})
                self.index = None
                self.metadata = []
                return False

            try:
                import faiss

                index = faiss.read_index(str(self.index_path))
                metadata = read_json(self.metadata_path, default=[])
                if index.ntotal != len(metadata):
                    logger.warning(
                        "Index and metadata count mismatch",
                        extra={"index_vectors": index.ntotal, "metadata_rows": len(metadata)},
                    )
                    self.index = None
                    self.metadata = []
                    return False
                self.index = index
                self.metadata = metadata
                logger.info("Loaded FAISS index", extra={"vectors": index.ntotal})
                return True
            except Exception:
                logger.exception("Failed to load FAISS index")
                self.index = None
                self.metadata = []
                return False

    def build(self, embeddings: np.ndarray, metadata: list[dict[str, Any]]) -> None:
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError("Cannot build FAISS index with no embeddings")
        if embeddings.shape[0] != len(metadata):
            raise ValueError("Embedding and metadata counts must match")

        vectors = np.asarray(embeddings, dtype="float32")
        dimension = vectors.shape[1]
        import faiss

        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)

        with self._lock:
            ensure_parent_dir(self.index_path)
            ensure_parent_dir(self.metadata_path)
            faiss.write_index(index, str(self.index_path))
            write_json(self.metadata_path, metadata)
            self.index = index
            self.metadata = metadata
            logger.info("Persisted FAISS index", extra={"vectors": index.ntotal, "dimension": dimension})

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        if self.index is None or not self.metadata:
            raise RuntimeError("Search index is not loaded. Run ingestion before searching.")

        vector = np.asarray(query_embedding, dtype="float32")
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)

        limit = min(top_k, len(self.metadata))
        scores, indices = self.index.search(vector, limit)

        matches: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            row = dict(self.metadata[int(idx)])
            row["score"] = float(score)
            matches.append(row)
        return matches
