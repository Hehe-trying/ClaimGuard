import functools
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings

from claimguard import config

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@functools.cache
def _model() -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed(texts: list[str]) -> list[list[float]]:
    vectors = _model().encode(
        texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False
    )
    return vectors.tolist()


def chroma_client(path: Path = config.CHROMA_DIR) -> ClientAPI:
    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
