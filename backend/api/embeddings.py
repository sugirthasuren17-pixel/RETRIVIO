"""Embed stored chunks and compare embedding models."""
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.api.documents import find
from backend.database.db import connect
from backend.embeddings import embedder

router = APIRouter(prefix="/api", tags=["embeddings"])


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    passages: list[str] = Field(min_length=1, max_length=20)


def check_model(model: str) -> None:
    if model not in embedder.MODELS:
        raise HTTPException(422, f"model must be one of {list(embedder.MODELS)}")


@router.post("/documents/{document_id}/embed")
def embed_document(document_id: str, model: str = embedder.MODELS[0]) -> dict:
    check_model(model)
    with connect() as conn:
        find(conn, document_id)
        rows = conn.execute(
            "SELECT chunk_index, text FROM chunks WHERE document_id = ? ORDER BY chunk_index", (document_id,)
        ).fetchall()
    if not rows:
        raise HTTPException(409, "No chunks. Process the document first")
    started = time.perf_counter()
    vectors = embedder.embed([row["text"] for row in rows], model)
    seconds = round(time.perf_counter() - started, 2)
    with connect() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
            [(document_id, row["chunk_index"], model, v.tobytes()) for row, v in zip(rows, vectors)],
        )
    return {"model": model, "chunks_embedded": len(rows), "dimensions": vectors.shape[1], "seconds": seconds}


@router.post("/embeddings/compare")
def compare(request: CompareRequest) -> list[dict]:
    results = []
    for model in embedder.MODELS:
        started = time.perf_counter()
        vectors = embedder.embed([request.query, *request.passages], model)
        scores = embedder.cosine_similarity(vectors[0], vectors[1:])
        ranking = [{"passage": request.passages[i], "score": round(float(scores[i]), 4)} for i in scores.argsort()[::-1]]
        results.append({"model": model, "seconds": round(time.perf_counter() - started, 2), "ranking": ranking})
    return results
