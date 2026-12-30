"""Central settings. Values can be overridden in a .env file."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    app_name: str = "RETRIVIO"
    upload_dir: Path = ROOT / "uploaded_documents"
    chroma_dir: Path = ROOT / "chroma_storage"
    ollama_url: str = "http://localhost:11434"
    frontend_origin: str = "http://localhost:5173"
    db_path: Path = ROOT / "retrivio.db"
    max_upload_mb: int = 20
    chunk_size: int = 800
    chunk_overlap: int = 150


@lru_cache
def get_settings() -> Settings:
    return Settings()
