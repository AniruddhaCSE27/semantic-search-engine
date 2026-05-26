def test_live_health_returns_ok(client):
    response = client.get("/health/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_health_reports_missing_index(client):
    client.app.state.vector_store.index = None
    client.app.state.vector_store.metadata = []

    response = client.get("/health/ready")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "not_ready"
    assert payload["index_loaded"] is False
    assert payload["chunk_count"] == 0


def test_root_returns_service_info(client):
    response = client.get("/")

    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "Semantic Search Engine"
    assert payload["version"]
    assert payload["environment"]
