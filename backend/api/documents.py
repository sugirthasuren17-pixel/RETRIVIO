"""Upload, list, process, inspect and delete documents."""
import hashlib
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile

from backend.config import get_settings
from backend.database.db import connect
from backend.document_processing.chunker import split_text
from backend.document_processing.cleaner import clean_text
from backend.document_processing.extractor import EXTRACTORS, extract
from backend.vector_store import chroma_store

log = logging.getLogger("retrivio")
router = APIRouter(prefix="/api/documents", tags=["documents"])


def stored_path(doc_id: str, file_type: str) -> Path:
    # Files are saved under a generated ID, never the user's filename.
    return get_settings().upload_dir / f"{doc_id}{file_type}"


def find(conn, doc_id: str) -> dict:
    row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Document not found")
    return dict(row)


@router.post("/upload")
def upload(files: list[UploadFile]) -> list[dict]:
    limit = get_settings().max_upload_mb * 1024 * 1024
    results = []
    for file in files:
        name = Path(file.filename or "unnamed").name
        suffix = Path(name).suffix.lower()
        data = file.file.read(limit + 1)
        if suffix not in EXTRACTORS:
            results.append({"filename": name, "result": "rejected", "reason": "Unsupported type"})
        elif not data or len(data) > limit:
            results.append({"filename": name, "result": "rejected", "reason": "Empty or too large"})
        else:
            digest = hashlib.sha256(data).hexdigest()
            with connect() as conn:
                old = conn.execute("SELECT id FROM documents WHERE sha256 = ?", (digest,)).fetchone()
                if old:
                    results.append({"filename": name, "result": "duplicate", "id": old["id"]})
                    continue
                doc_id = uuid.uuid4().hex
                stored_path(doc_id, suffix).write_bytes(data)
                conn.execute(
                    "INSERT INTO documents (id, filename, file_type, size_bytes, sha256) VALUES (?, ?, ?, ?, ?)",
                    (doc_id, name, suffix, len(data), digest),
                )
            results.append({"filename": name, "result": "uploaded", "id": doc_id})
    return results


@router.get("")
def list_documents() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
        return [dict(row) for row in rows]


@router.post("/{document_id}/process")
def process(document_id: str, chunk_size: int | None = None, overlap: int | None = None) -> dict:
    settings = get_settings()
    size = settings.chunk_size if chunk_size is None else chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap
    if size < 100 or not 0 <= overlap < size // 2:
        raise HTTPException(422, "chunk_size must be >= 100 and overlap less than half of it")
    with connect() as conn:
        doc = find(conn, document_id)
    try:
        pages = extract(stored_path(document_id, doc["file_type"]))
        status, error = "processed", None
    except Exception as exc:  # parsers raise many different error types
        log.exception("Processing failed for %s", document_id)
        pages, status, error = [], "failed", str(exc)
    # Chunk each page separately so every chunk has one exact page number.
    chunks = [(n, piece) for n, t in pages for piece in split_text(clean_text(t), size, overlap)]
    page_count = len(pages) if pages and doc["file_type"] == ".pdf" else None
    chroma_store.remove(document_id)  # old vectors no longer match the new chunks
    with connect() as conn:
        conn.execute("DELETE FROM pages WHERE document_id = ?", (document_id,))
        conn.executemany("INSERT INTO pages VALUES (?, ?, ?)", [(document_id, n, t) for n, t in pages])
        conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        conn.executemany(
            "INSERT INTO chunks VALUES (?, ?, ?, ?)",
            [(document_id, i, n, piece) for i, (n, piece) in enumerate(chunks)],
        )
        conn.execute(
            "UPDATE documents SET status = ?, error = ?, page_count = ?, char_count = ? WHERE id = ?",
            (status, error, page_count, sum(len(t) for _, t in pages), document_id),
        )
        average = round(sum(len(c) for _, c in chunks) / len(chunks)) if chunks else 0
        return find(conn, document_id) | {"chunk_count": len(chunks), "avg_chunk_chars": average}


@router.get("/{document_id}/chunks")
def get_chunks(document_id: str) -> list[dict]:
    with connect() as conn:
        find(conn, document_id)
        rows = conn.execute(
            "SELECT chunk_index, page_number, text FROM chunks WHERE document_id = ? ORDER BY chunk_index",
            (document_id,),
        ).fetchall()
        return [dict(row) for row in rows]


@router.get("/{document_id}/text")
def get_text(document_id: str) -> list[dict]:
    with connect() as conn:
        find(conn, document_id)
        rows = conn.execute(
            "SELECT page_number, text FROM pages WHERE document_id = ? ORDER BY page_number", (document_id,)
        ).fetchall()
        return [dict(row) for row in rows]


@router.delete("/{document_id}")
def delete(document_id: str) -> dict:
    with connect() as conn:
        doc = find(conn, document_id)
        chroma_store.remove(document_id)
        stored_path(document_id, doc["file_type"]).unlink(missing_ok=True)
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    return {"deleted": document_id}
