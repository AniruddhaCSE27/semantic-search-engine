from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.main import app


class FakeVectorStore:
    def __init__(self) -> None:
        self.is_loaded = False
        self.chunk_count = 0


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    with TestClient(app) as test_client:
        app.state.settings.default_top_k = 3
        app.state.settings.data_dir = Path("data/sample_docs")
        app.state.settings.faiss_index_path = Path("storage/faiss.index")
        app.state.settings.metadata_path = Path("storage/metadata.json")
        yield test_client


@pytest.fixture()
def fake_ready_index() -> FakeVectorStore:
    store = FakeVectorStore()
    store.is_loaded = True
    store.chunk_count = 2
    return store


@pytest.fixture()
def fake_settings() -> SimpleNamespace:
    return SimpleNamespace(
        default_top_k=3,
        data_dir=Path("data/sample_docs"),
        faiss_index_path=Path("storage/faiss.index"),
        metadata_path=Path("storage/metadata.json"),
    )
