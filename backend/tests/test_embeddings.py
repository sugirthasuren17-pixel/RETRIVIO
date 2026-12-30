import numpy as np

from backend.embeddings import embedder
from backend.tests.test_documents import client, upload  # noqa: F401


class FakeModel:
    """Stands in for the real model so tests need no download."""

    def encode(self, texts):
        return np.array([[len(t), t.count("a"), 1.0] for t in texts])


def test_cosine():
    scores = embedder.cosine_similarity(np.array([1.0, 0.0]), np.array([[2.0, 0.0], [0.0, 3.0]]))
    assert np.allclose(scores, [1.0, 0.0])


def test_embed_document(client, monkeypatch):  # noqa: F811
    monkeypatch.setattr(embedder, "load_model", lambda name: FakeModel())
    doc_id = upload(client, "a.txt", b"some text about data")["id"]
    assert client.post(f"/api/documents/{doc_id}/embed").status_code == 409
    client.post(f"/api/documents/{doc_id}/process")
    body = client.post(f"/api/documents/{doc_id}/embed").json()
    assert (body["chunks_embedded"], body["dimensions"]) == (1, 3)
    assert client.post(f"/api/documents/{doc_id}/embed?model=nope").status_code == 422
