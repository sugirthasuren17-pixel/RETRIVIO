"""RETRIVIO API entry point."""
import logging
import urllib.request

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.documents import router as documents_router
from backend.api.embeddings import router as embeddings_router
from backend.api.vectors import router as vectors_router
from backend.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("retrivio")

settings = get_settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.chroma_dir.mkdir(parents=True, exist_ok=True)

app = FastAPI(title=settings.app_name, version="0.1.0")
app.include_router(documents_router)
app.include_router(embeddings_router)
app.include_router(vectors_router)
# CORS lets the React dev server (another port) call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_origin],
    allow_methods=["*"],
    allow_headers=["*"],
)


def ollama_running() -> bool:
    try:
        with urllib.request.urlopen(settings.ollama_url, timeout=2) as response:
            return response.status == 200
    except (OSError, ValueError) as error:
        log.warning("Ollama not reachable: %s", error)
        return False


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "app": settings.app_name, "ollama_running": ollama_running()}
