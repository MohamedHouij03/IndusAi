"""Stage 6 - Indexing and storage in a persistent ChromaDB collection.

* One collection per (parsing mode, embedding model): vectors of different models are not comparable,
  and the baseline / table-aware experiments must not mix their chunks.
* Distance: cosine (``hnsw:space = cosine``). Chroma returns the cosine *distance* d = 1 - cos(q, c);
  IndusAI reports the cosine *similarity* s = 1 - d (1 = same direction, 0 = unrelated).
* Re-indexing a document first deletes all its vectors (``where={"document_id": id}``), so no stale or
  duplicated chunks remain; chunk IDs are deterministic.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from backend.rag.chunking import Chunk

logger = logging.getLogger(__name__)


@dataclass
class StoredChunk:
    chunk_id: str
    text: str
    metadata: dict
    distance: float | None = None

    @property
    def similarity(self) -> float | None:
        return None if self.distance is None else round(1.0 - float(self.distance), 4)


def collection_name(parsing_mode: str, embedder_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", embedder_name).strip("-").lower()[:40]
    mode = "tbl" if parsing_mode == "table_aware" else "txt"
    return f"indusai-{mode}-{slug}"


def build_where(document_ids: list[int] | None = None, categories: list[str] | None = None) -> dict | None:
    """Metadata filter for ChromaDB (document and/or category)."""
    clauses = []
    if document_ids:
        clauses.append({"document_id": {"$in": [int(i) for i in document_ids]}})
    if categories:
        clauses.append({"category": {"$in": list(categories)}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class VectorStore:
    def __init__(self, path: Path, name: str, client=None) -> None:  # noqa: ANN001
        import chromadb  # noqa: PLC0415
        from chromadb.config import Settings as ChromaSettings  # noqa: PLC0415

        self.path = path
        self.name = name
        self._lock = threading.RLock()
        if client is None:
            path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
        self._client = client
        self._collection = client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        self._version = 0  # incremented on every write (used to refresh the keyword index)

    @property
    def version(self) -> int:
        return self._version

    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        """Replace the vectors of the chunks' document(s) with the given chunks."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        with self._lock:
            for document_id in {chunk.document_id for chunk in chunks}:
                self._collection.delete(where={"document_id": document_id})
            for start in range(0, len(chunks), 500):
                batch = chunks[start : start + 500]
                self._collection.add(
                    ids=[chunk.chunk_id for chunk in batch],
                    embeddings=vectors[start : start + 500],
                    documents=[chunk.text for chunk in batch],
                    metadatas=[chunk.metadata() for chunk in batch],
                )
            self._version += 1
        return len(chunks)

    def delete_document(self, document_id: int) -> None:
        with self._lock:
            self._collection.delete(where={"document_id": int(document_id)})
            self._version += 1

    def count(self) -> int:
        with self._lock:
            return self._collection.count()

    def count_by_document(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        with self._lock:
            records = self._collection.get(include=["metadatas"])
        for meta in records["metadatas"] or []:
            counts[int(meta["document_id"])] = counts.get(int(meta["document_id"]), 0) + 1
        return counts

    def document_ids(self) -> set[int]:
        return set(self.count_by_document())

    def get_chunks(self, document_id: int | None = None, limit: int | None = None, offset: int = 0,
                   include_embeddings: bool = False) -> list[StoredChunk]:
        include = ["documents", "metadatas"] + (["embeddings"] if include_embeddings else [])
        with self._lock:
            records = self._collection.get(
                where={"document_id": int(document_id)} if document_id is not None else None,
                include=include,
            )
        items = [
            StoredChunk(chunk_id, text, meta)
            for chunk_id, text, meta in zip(records["ids"], records["documents"], records["metadatas"], strict=True)
        ]
        items.sort(key=lambda c: (int(c.metadata.get("document_id", 0)), int(c.metadata.get("chunk_index", 0))))
        return items[offset : offset + limit if limit else None]

    def get_embeddings(self, chunk_ids: list[str]) -> dict[str, list[float]]:
        if not chunk_ids:
            return {}
        with self._lock:
            records = self._collection.get(ids=list(chunk_ids), include=["embeddings"])
        return {cid: list(map(float, emb)) for cid, emb in zip(records["ids"], records["embeddings"], strict=True)}

    def query(self, vector: list[float], n_results: int, where: dict | None = None) -> list[StoredChunk]:
        with self._lock:
            total = self._collection.count()
            if total == 0:
                return []
            result = self._collection.query(
                query_embeddings=[vector],
                n_results=min(n_results, total),
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        return [
            StoredChunk(chunk_id, text, meta, float(distance))
            for chunk_id, text, meta, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
            )
        ]

    def reset(self) -> None:
        """Delete every vector of this collection."""
        with self._lock:
            self._client.delete_collection(self.name)
            self._collection = self._client.get_or_create_collection(
                name=self.name, metadata={"hnsw:space": "cosine"}, embedding_function=None
            )
            self._version += 1
