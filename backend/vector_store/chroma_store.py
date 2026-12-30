"""Persistent vector storage and search with ChromaDB."""
from functools import lru_cache

from backend.config import get_settings
from backend.embeddings.embedder import MODELS


@lru_cache(maxsize=4)
def _client(path: str):
    import chromadb

    return chromadb.PersistentClient(path=path)


def _collection(model: str):
    # One collection per model: vectors from different models are not comparable.
    return _client(str(get_settings().chroma_dir)).get_or_create_collection(
        model.split("/")[-1], metadata={"hnsw:space": "cosine"}, embedding_function=None
    )


def add(model: str, rows: list[dict]) -> None:
    _collection(model).upsert(
        ids=[f"{r['document_id']}:{r['chunk_index']}" for r in rows],
        embeddings=[r["vector"] for r in rows],
        documents=[r["text"] for r in rows],
        # page 0 means "no page number" (Chroma metadata cannot be None).
        metadatas=[{"document_id": r["document_id"], "page": r["page_number"] or 0} for r in rows],
    )


def remove(document_id: str) -> None:
    for model in MODELS:
        _collection(model).delete(where={"document_id": document_id})


def search(model: str, vector, top_k: int, document_id: str | None = None) -> list[dict]:
    found = _collection(model).query(
        query_embeddings=[vector],
        n_results=top_k,
        where={"document_id": document_id} if document_id else None,
    )
    return [
        {"document_id": meta["document_id"], "page_number": meta["page"] or None,
         "text": text, "score": round(1 - distance, 4)}
        for meta, text, distance in zip(found["metadatas"][0], found["documents"][0], found["distances"][0])
    ]
