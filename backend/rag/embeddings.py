"""Stage 5 - Embeddings.

Default model: ``intfloat/multilingual-e5-small`` (Sentence Transformers, 384 dimensions, runs on CPU,
English and French). The same embedder instance encodes documents at indexing time and questions at
query time. E5 models expect the prefixes "passage: " and "query: ". Vectors are L2-normalized, so the
dot product equals the cosine similarity.

``HashingEmbedder`` is a deterministic lexical embedding used by unit tests and as an offline fallback
(no model download); it is not used for the reported results.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import unicodedata
import zlib
from typing import Protocol

from backend.config import Settings

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Sentence Transformers model running locally on CPU."""

    def __init__(self, model_name: str, batch_size: int = 16) -> None:
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415 - heavy import

        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")
        self._batch_size = batch_size
        self._e5 = "e5" in model_name.lower()
        getter = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dimension = int(getter())
        self.max_seq_length = int(getattr(self._model, "max_seq_length", 0) or 0)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True, batch_size=self._batch_size,
                                     show_progress_bar=False)
        return [vector.tolist() for vector in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode([f"passage: {t}" if self._e5 else t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([f"query: {text}" if self._e5 else text])[0]


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


class HashingEmbedder:
    """Deterministic lexical embedding (hashed words and character 4-grams). Test double / offline fallback."""

    def __init__(self, dimension: int = 1024) -> None:
        self.name = f"hashing-{dimension}"
        self.dimension = dimension
        self.max_seq_length = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        words = re.findall(r"[a-z0-9]+", _fold(text))
        features = list(words)
        for word in words:
            padded = f"#{word}#"
            features.extend(padded[i : i + 4] for i in range(max(1, len(padded) - 3)))
        for feature in features:
            digest = zlib.crc32(feature.encode())
            vector[digest % self.dimension] += 1.0 if digest & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


_lock = threading.Lock()
_cache: dict[str, Embedder] = {}


def load_embedder(settings: Settings) -> Embedder:
    """Return the configured embedder (cached per model). The same instance serves indexing and queries."""
    key = "hashing" if settings.embedding_backend == "hashing" else settings.embedding_model
    with _lock:
        if key not in _cache:
            if settings.embedding_backend == "hashing":
                _cache[key] = HashingEmbedder()
            else:
                logger.info("loading embedding model", extra={"model": settings.embedding_model})
                _cache[key] = SentenceTransformerEmbedder(settings.embedding_model)
        return _cache[key]


def clear_embedder_cache() -> None:
    with _lock:
        _cache.clear()
