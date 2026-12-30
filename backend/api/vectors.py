"""Index stored embeddings and run similarity search."""
import time
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.api.documents import find
from backend.api.embeddings import check_model
from backend.database.db import connect
from backend.embeddings import embedder
from backend.vector_store import chroma_store, faiss_store, rows

router = APIRouter(prefix="/api", tags=["vectors"])


class VectorQuery(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    backend: Literal["chroma", "faiss"] = "chroma"
    model: str = embedder.MODELS[0]
    top_k: int = Field(5, ge=1, le=20)
    document_id: str | None = None


@router.post("/documents/{document_id}/index")
def index_document(document_id: str, model: str = embedder.MODELS[0]) -> dict:
    check_model(model)
    with connect() as conn:
        find(conn, document_id)
    found = rows.load(model, document_id)
    if not found:
        raise HTTPException(409, "No embeddings. Embed the document first")
    chroma_store.add(model, found)
    return {"indexed": len(found), "model": model}


@router.post("/vectors/search")
def vector_search(request: VectorQuery) -> dict:
    check_model(request.model)
    vector = embedder.embed([request.query], request.model)[0]
    store = chroma_store if request.backend == "chroma" else faiss_store
    started = time.perf_counter()
    results = store.search(request.model, vector, request.top_k, request.document_id)
    milliseconds = round((time.perf_counter() - started) * 1000, 2)
    return {"backend": request.backend, "search_ms": milliseconds, "results": results}
