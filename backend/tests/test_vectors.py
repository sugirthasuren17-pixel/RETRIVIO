from backend.config import get_settings
from backend.embeddings import embedder
from backend.tests.test_documents import client, upload  # noqa: F401
from backend.tests.test_embeddings import FakeModel


def test_index_search_delete(client, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(get_settings(), "chroma_dir", tmp_path / "chroma")
    monkeypatch.setattr(embedder, "load_model", lambda name: FakeModel())
    doc_id = upload(client, "a.txt", b"some text about data")["id"]
    client.post(f"/api/documents/{doc_id}/process")
    client.post(f"/api/documents/{doc_id}/embed")
    assert client.post(f"/api/documents/{doc_id}/index").json()["indexed"] == 1

    def search(backend):
        return client.post("/api/vectors/search", json={"query": "data", "backend": backend}).json()["results"]

    assert search("chroma")[0]["document_id"] == doc_id
    assert search("faiss")[0]["document_id"] == doc_id
    client.delete(f"/api/documents/{doc_id}")
    assert search("chroma") == [] and search("faiss") == []
