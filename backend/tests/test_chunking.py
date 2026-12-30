import pytest

from backend.document_processing.chunker import split_text
from backend.document_processing.cleaner import clean_text


def test_cleaning():
    assert clean_text("infor-\nmation  is\nhere\n\n\n\nnext") == "information is here\n\nnext"


def test_chunks_overlap_and_cover_text():
    words = [f"word{i}" for i in range(500)]
    chunks = split_text(" ".join(words), size=300, overlap=60)
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert set(words) == {word for chunk in chunks for word in chunk.split()}
    assert chunks[1].split()[0] in chunks[0].split()


def test_bad_settings():
    with pytest.raises(ValueError):
        split_text("text", size=200, overlap=150)
