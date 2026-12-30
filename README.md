# RETRIVIO
Intelligence Beyond Information.

## Setup (Windows PowerShell, from this folder)
    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
    Copy-Item .env.example .env
    .\.venv\Scripts\python.exe -m pytest
    .\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload

Health check: http://127.0.0.1:8000/api/health
API docs: http://127.0.0.1:8000/docs

## Progress
- [x] Phase 1: setup
- [x] Phase 2: upload and text extraction
- [x] Phase 3: cleaning and chunking
- [x] Phase 4: embeddings
- [x] Phase 5: ChromaDB and FAISS
- [ ] Phases 6-14
