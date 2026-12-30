"""Turn text into vectors with Sentence Transformers."""
from functools import lru_cache

import numpy as np

MODELS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    "BAAI/bge-small-en-v1.5",
)


@lru_cache(maxsize=len(MODELS))
def load_model(name: str):
    # Imported here so the API starts quickly; the model loads on first use.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed(texts: list[str], model: str = MODELS[0]) -> np.ndarray:
    if model not in MODELS:
        raise ValueError(f"Unknown model. Choose one of: {', '.join(MODELS)}")
    return np.asarray(load_model(model).encode(texts), dtype=np.float32)


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine of the angle between one vector and each row of a matrix."""
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    return matrix @ query / np.clip(norms, 1e-12, None)
