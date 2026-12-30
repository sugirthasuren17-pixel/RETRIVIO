"""Exact search with FAISS, built from SQLite so it is never out of date."""
import numpy as np

from backend.vector_store import rows as stored


def search(model: str, vector, top_k: int, document_id: str | None = None) -> list[dict]:
    import faiss

    rows = stored.load(model, document_id)
    if not rows:
        return []
    matrix = np.array([r["vector"] for r in rows], dtype=np.float32)
    query = np.array([vector], dtype=np.float32)
    # After L2 normalisation, inner product equals cosine similarity.
    faiss.normalize_L2(matrix)
    faiss.normalize_L2(query)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    scores, positions = index.search(query, min(top_k, len(rows)))
    return [
        {"document_id": rows[i]["document_id"], "page_number": rows[i]["page_number"],
         "text": rows[i]["text"], "score": round(float(s), 4)}
        for s, i in zip(scores[0], positions[0])
    ]
