"""Turn PDF, DOCX and TXT files into (page_number, text) pairs."""
from pathlib import Path

import pymupdf
from docx import Document
from docx.table import Table

Page = tuple[int | None, str]


def extract_pdf(path: Path) -> list[Page]:
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("PDF is password protected")
        return [(number, page.get_text()) for number, page in enumerate(pdf, start=1)]


def extract_docx(path: Path) -> list[Page]:
    # Word files store no fixed pages, so page_number is None.
    parts = []
    for block in Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            parts += [" | ".join(c.text for c in row.cells) for row in block.rows]
        else:
            parts.append(block.text)
    return [(None, "\n".join(parts))]


def extract_txt(path: Path) -> list[Page]:
    return [(None, path.read_text(encoding="utf-8-sig", errors="replace"))]


EXTRACTORS = {".pdf": extract_pdf, ".docx": extract_docx, ".txt": extract_txt}


def extract(path: Path) -> list[Page]:
    pages = EXTRACTORS[path.suffix.lower()](path)
    if not any(text.strip() for _, text in pages):
        raise ValueError("No text found (a scanned PDF would need OCR)")
    return pages
