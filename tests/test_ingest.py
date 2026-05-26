from pathlib import Path


class StubIngestionService:
    def __init__(self) -> None:
        self.received_path: Path | None = None

    def ingest_folder(self, data_dir: Path) -> dict[str, int]:
        self.received_path = data_dir
        return {"document_count": 3, "chunk_count": 9}


def test_ingest_endpoint_returns_counts(client):
    service = StubIngestionService()
    client.app.state.ingestion_service = service

    response = client.post("/ingest")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    assert payload["document_count"] == 3
    assert payload["chunk_count"] == 9
    assert payload["index_path"] == "storage/faiss.index"
    assert payload["metadata_path"] == "storage/metadata.json"
    assert service.received_path == Path("data/sample_docs")


def test_ingest_missing_folder_returns_404(client):
    class MissingFolderService:
        def ingest_folder(self, data_dir: Path) -> dict[str, int]:
            raise FileNotFoundError("Documents folder not found")

    client.app.state.ingestion_service = MissingFolderService()

    response = client.post("/ingest")

    assert response.status_code == 404
    assert "Documents folder not found" in response.json()["detail"]
