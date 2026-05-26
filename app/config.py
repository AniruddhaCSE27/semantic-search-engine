from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(default="Semantic Search Engine", alias="APP_NAME")
    app_version: str = Field(default="1.0.0", alias="APP_VERSION")
    environment: str = Field(default="development", alias="ENVIRONMENT")
    embedding_model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL_NAME")
    data_dir: Path = Field(default=Path("data/sample_docs"), alias="DATA_DIR")
    faiss_index_path: Path = Field(default=Path("storage/faiss.index"), alias="FAISS_INDEX_PATH")
    metadata_path: Path = Field(default=Path("storage/metadata.json"), alias="METADATA_PATH")
    default_top_k: int = Field(default=3, alias="DEFAULT_TOP_K", ge=1, le=50)
    chunk_size: int = Field(default=420, alias="CHUNK_SIZE", ge=100, le=2000)
    chunk_overlap: int = Field(default=80, alias="CHUNK_OVERLAP", ge=0, le=500)
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")


@lru_cache
def get_settings() -> Settings:
    return Settings()
