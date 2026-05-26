# Semantic Search Engine

Production-ready embedding-based document retrieval API built with FastAPI, Sentence Transformers, and FAISS.

This project demonstrates how to ingest plain-text documents, split them into retrieval-friendly chunks, embed them with a local transformer model, persist vectors in FAISS, and expose semantic search through clean HTTP APIs.

## Architecture

```text
Documents (.txt)
    -> ingestion service
    -> chunking with overlap
    -> Sentence Transformers embeddings
    -> normalized vectors
    -> FAISS inner-product index
    -> JSON metadata store
    -> FastAPI search endpoint
```

Cosine-style similarity is implemented by normalizing embeddings and using a FAISS `IndexFlatIP` index. Metadata is stored separately in JSON so search results can return chunk text, source document, chunk id, and similarity score.

## Features

- Document ingestion from a configured folder
- Practical character-based chunking with overlap
- Local embedding generation with `sentence-transformers/all-MiniLM-L6-v2`
- FAISS vector indexing with persisted index files
- Semantic search API with top-k retrieval
- Liveness and readiness health endpoints
- Environment-based configuration
- Structured application logging
- Clean JSON error responses
- Docker-ready runtime
- Deterministic pytest coverage for core API behavior

## Folder Structure

```text
semantic-search-engine/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── schema.py
│   ├── embeddings.py
│   ├── faiss_store.py
│   ├── ingestion.py
│   ├── search.py
│   ├── utils.py
│   └── routers/
│       ├── health.py
│       ├── search.py
│       └── ingest.py
├── data/
│   └── sample_docs/
├── storage/
├── tests/
├── scripts/
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .env.example
└── README.md
```

## Local Setup

From Windows PowerShell:

```powershell
cd C:\python\semantic-search-engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

The first ingestion or search that needs embeddings will download the configured Sentence Transformers model if it is not already cached locally.

## Configuration

Environment variables are loaded from `.env` when present:

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `Semantic Search Engine` | Service display name |
| `APP_VERSION` | `1.0.0` | API version |
| `ENVIRONMENT` | `development` | Enables docs in development |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `DATA_DIR` | `data/sample_docs` | Folder containing `.txt` documents |
| `FAISS_INDEX_PATH` | `storage/faiss.index` | Persisted FAISS index path |
| `METADATA_PATH` | `storage/metadata.json` | Persisted metadata path |
| `DEFAULT_TOP_K` | `3` | Default search result count |

## Build the Index

You can build the vector index from the command line:

```powershell
python scripts\build_index.py
```

Or through the API after starting the server:

```powershell
curl.exe -X POST http://localhost:8000/ingest
```

## Start the API

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open the interactive API docs in development:

```text
http://localhost:8000/docs
```

## API Endpoints

### `GET /`

Returns service metadata.

### `GET /health/live`

Liveness probe for process health.

```powershell
curl.exe http://localhost:8000/health/live
```

### `GET /health/ready`

Readiness probe that reports whether a FAISS index is loaded.

```powershell
curl.exe http://localhost:8000/health/ready
```

### `POST /ingest`

Reads `.txt` documents from `DATA_DIR`, chunks them, embeds them, persists FAISS index and metadata, and loads the index into the running API.

```powershell
curl.exe -X POST http://localhost:8000/ingest
```

### `POST /search`

Runs semantic search over the loaded index.

```powershell
curl.exe -X POST http://localhost:8000/search `
  -H "Content-Type: application/json" `
  -d "{\"query\":\"How do containers help cloud deployment?\",\"top_k\":3}"
```

Example response:

```json
{
  "query": "How do containers help cloud deployment?",
  "top_k": 3,
  "matches": [
    {
      "chunk_id": "doc2-0000",
      "source": "doc2.txt",
      "text": "Cloud deployment is the process...",
      "score": 0.72
    }
  ]
}
```

## Docker Usage

Build the image:

```powershell
docker build -t semantic-search-engine .
```

Run the API:

```powershell
docker run --rm -p 8000:8000 --name semantic-search-engine semantic-search-engine
```

Build the index inside a container:

```powershell
docker run --rm semantic-search-engine python scripts/build_index.py
```

For persistent indexes, mount `storage` as a volume:

```powershell
docker run --rm -p 8000:8000 -v ${PWD}\storage:/app/storage semantic-search-engine
```

## Testing

```powershell
pytest
```

The tests replace embedding and search dependencies with deterministic stubs at the API boundary, so they validate endpoint behavior without requiring model downloads during test execution.

## Future Improvements

- Add batch document upload APIs
- Support PDF, Markdown, and HTML parsers
- Add user/project namespaces for multi-tenant retrieval
- Add hybrid lexical plus vector retrieval
- Add reranking with a cross-encoder model
- Add OpenTelemetry tracing and Prometheus metrics
- Add CI workflow for linting, tests, and Docker builds

## Resume-Ready Summary

- Built an embedding-based semantic search engine for intelligent document retrieval using Sentence Transformers and FAISS.
- Implemented vector indexing and similarity search to enable context-aware retrieval beyond keyword matching.
- Developed FastAPI endpoints for document ingestion and semantic querying in a modular, production-ready architecture.
- Containerized the application using Docker and added automated tests for reliability.
