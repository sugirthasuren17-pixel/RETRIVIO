import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Keep test files away from your real data.
    monkeypatch.setattr(get_settings(), "upload_dir", tmp_path)
    monkeypatch.setattr(get_settings(), "db_path", tmp_path / "test.db")
    return TestClient(app)


def upload(client, name, data):
    return client.post("/api/documents/upload", files=[("files", (name, data))]).json()[0]


def test_pdf_lifecycle(client):
    pdf = pymupdf.open()
    for text in ("first page", "second page"):
        pdf.new_page().insert_text((72, 72), text)
    data = pdf.tobytes()

    doc_id = upload(client, "a.pdf", data)["id"]
    assert upload(client, "copy.pdf", data)["result"] == "duplicate"
    processed = client.post(f"/api/documents/{doc_id}/process").json()
    assert (processed["status"], processed["page_count"]) == ("processed", 2)
    pages = client.get(f"/api/documents/{doc_id}/text").json()
    assert pages[1]["page_number"] == 2 and "second" in pages[1]["text"]
    chunks = client.get(f"/api/documents/{doc_id}/chunks").json()
    assert [c["page_number"] for c in chunks] == [1, 2]
    assert client.post(f"/api/documents/{doc_id}/process?chunk_size=200&overlap=150").status_code == 422
    assert client.delete(f"/api/documents/{doc_id}").status_code == 200
    assert client.get("/api/documents").json() == []


def test_bad_files(client):
    assert upload(client, "x.exe", b"abc")["result"] == "rejected"
    doc_id = upload(client, "broken.pdf", b"not a pdf")["id"]
    assert client.post(f"/api/documents/{doc_id}/process").json()["status"] == "failed"
