"""Read stored chunks and their vectors from SQLite."""
import numpy as np

from backend.database.db import connect


def load(model: str, document_id: str | None = None) -> list[dict]:
    sql = """SELECT c.document_id, c.chunk_index, c.page_number, c.text, e.vector
             FROM embeddings e JOIN chunks c USING (document_id, chunk_index)
             WHERE e.model = ?"""
    params = [model]
    if document_id:
        sql += " AND c.document_id = ?"
        params.append(document_id)
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) | {"vector": np.frombuffer(r["vector"], dtype=np.float32)} for r in rows]
