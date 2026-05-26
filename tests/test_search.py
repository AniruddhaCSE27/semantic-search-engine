class StubSearchService:
    def search(self, query: str, top_k: int) -> list[dict]:
        return [
            {
                "chunk_id": "doc1-0000",
                "source": "doc1.txt",
                "text": "Machine learning systems learn patterns from data.",
                "score": 0.91,
            },
            {
                "chunk_id": "doc2-0001",
                "source": "doc2.txt",
                "text": "Cloud deployments use containers and health checks.",
                "score": 0.62,
            },
        ][:top_k]


def test_search_endpoint_returns_matches(client):
    client.app.state.search_service = StubSearchService()

    response = client.post("/search", json={"query": "How do models learn from data?", "top_k": 2})

    assert response.status_code == 200
    payload = response.json()
    assert payload["query"] == "How do models learn from data?"
    assert payload["top_k"] == 2
    assert len(payload["matches"]) == 2
    assert payload["matches"][0]["source"] == "doc1.txt"
    assert payload["matches"][0]["score"] == 0.91


def test_search_endpoint_rejects_empty_query(client):
    response = client.post("/search", json={"query": "   ", "top_k": 3})

    assert response.status_code == 422


def test_search_without_index_returns_conflict(client):
    class MissingIndexSearchService:
        def search(self, query: str, top_k: int) -> list[dict]:
            raise RuntimeError("Search index is not loaded. Run ingestion before searching.")

    client.app.state.search_service = MissingIndexSearchService()

    response = client.post("/search", json={"query": "security controls", "top_k": 3})

    assert response.status_code == 409
    assert "Search index is not loaded" in response.json()["detail"]
