"""Stage 7 - Retrieval: Top-k search with metadata filters.

Three strategies (RETRIEVAL_MODE or per request):

* ``semantic`` - cosine similarity between the query embedding and the chunk embeddings (ChromaDB).
* ``keyword``  - BM25 (Okapi, k1 = 1.5, b = 0.75) over the chunk text, title and section. Exact
                 technical tokens (part numbers such as STP40NF10, symbols such as RDS(on)) are matched
                 literally, which embeddings handle poorly.
* ``hybrid``   - Reciprocal Rank Fusion of both rankings: fused = sum(1 / (60 + rank)).

Multi-document coverage: when a question names two or more indexed documents by their key (part number, e.g.
"Compare the RDS(on) of the STP60NF06 and the STP40NF10"), the Top-k reserves top_k // n slots for the best chunks of
each named document before filling the rest by rank. Without it, one document can take every slot and the
comparison is answered from one side only.

Scores returned with every chunk:

* ``semantic_score`` - cosine similarity in [-1, 1] (in practice 0.7-0.9 for E5 models); computed for every
  returned chunk, whatever the strategy. Used for the insufficient-information threshold.
* ``keyword_score``  - raw BM25 score (unbounded, comparable only within one query); 0 if no term matches.
* ``fused_score``    - RRF score (hybrid only); ranking criterion of hybrid retrieval.
"""

from __future__ import annotations

import math
import re
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass

from backend.rag.embeddings import Embedder
from backend.rag.vector_store import StoredChunk, VectorStore, build_where

RRF_K = 60
_TOKEN = re.compile(r"[a-z0-9]+(?:[.][0-9]+)?(?:\([a-z0-9]+\))?")
_STOPWORDS = set(
    """a an and are as at be by does do for from has have how in is it its of on or the this to what which
    with when where who why can could should would there their than then these those was were will
    le la les un une des du de et est en au aux pour par sur que qui quel quelle quels quelles dans avec ce
    cette ces il elle son sa ses leur est-ce""".split()
)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: int
    document_key: str
    title: str
    filename: str
    category: str
    page: int
    section: str | None
    text: str
    source_url: str | None
    contains_table: bool
    semantic_score: float | None = None
    keyword_score: float | None = None
    fused_score: float | None = None
    rank: int = 0
    method: str = "semantic"

    @classmethod
    def from_stored(cls, stored: StoredChunk) -> RetrievedChunk:
        meta = stored.metadata
        return cls(
            chunk_id=stored.chunk_id,
            document_id=int(meta.get("document_id", 0)),
            document_key=str(meta.get("document_key", "")),
            title=str(meta.get("title", "")),
            filename=str(meta.get("filename", "")),
            category=str(meta.get("category", "")),
            page=int(meta.get("page", 0) or 0),
            section=str(meta.get("section") or "") or None,
            text=stored.text,
            source_url=str(meta.get("source_url") or "") or None,
            contains_table=bool(meta.get("contains_table", False)),
            semantic_score=stored.similarity,
        )


def tokenize(text: str) -> list[str]:
    """Lower-case, accent-free tokens; 'RDS(on)' becomes 'rdson', numbers keep their decimals."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    tokens = []
    for token in _TOKEN.findall(text):
        token = token.replace("(", "").replace(")", "")
        if token not in _STOPWORDS:
            tokens.append(token)
    return tokens


class BM25Index:
    """Minimal Okapi BM25 over the chunks of a vector-store collection (rebuilt when the store changes)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._chunks: list[StoredChunk] = []
        self._tf: list[Counter[str]] = []
        self._lengths: list[int] = []
        self._df: Counter[str] = Counter()
        self._avg = 0.0
        self._version = -1
        self._lock = threading.Lock()

    def refresh(self, store: VectorStore) -> None:
        with self._lock:
            if self._version == store.version and self._chunks:
                return
            chunks = store.get_chunks()
            self._chunks = chunks
            self._tf = []
            self._df = Counter()
            for chunk in chunks:
                meta = chunk.metadata
                counts = Counter(tokenize(f"{meta.get('title', '')} {meta.get('section', '')} {chunk.text}"))
                self._tf.append(counts)
                self._df.update(counts.keys())
            self._lengths = [sum(tf.values()) for tf in self._tf]
            self._avg = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
            self._version = store.version

    def document_keys(self) -> list[str]:
        return sorted({str(chunk.metadata.get("document_key") or "").lower() for chunk in self._chunks} - {""})

    def search(self, query: str, n_results: int, document_ids: list[int] | None = None,
               categories: list[str] | None = None) -> list[tuple[StoredChunk, float]]:
        terms = tokenize(query)
        total = len(self._chunks)
        if not terms or total == 0:
            return []
        scored = []
        for index, chunk in enumerate(self._chunks):
            meta = chunk.metadata
            if document_ids and int(meta.get("document_id", 0)) not in document_ids:
                continue
            if categories and meta.get("category") not in categories:
                continue
            tf, length, score = self._tf[index], self._lengths[index], 0.0
            for term in terms:
                if term not in tf:
                    continue
                idf = math.log(1 + (total - self._df[term] + 0.5) / (self._df[term] + 0.5))
                freq = tf[term]
                score += idf * freq * (self.k1 + 1) / (freq + self.k1 * (1 - self.b + self.b * length / (self._avg or 1)))
            if score > 0:
                scored.append((chunk, round(score, 4)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:n_results]


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder
        self.bm25 = BM25Index()

    def semantic_search(self, query: str, top_k: int, document_ids: list[int] | None = None,
                        categories: list[str] | None = None) -> list[RetrievedChunk]:
        vector = self.embedder.embed_query(query)
        stored = self.store.query(vector, top_k, build_where(document_ids, categories))
        hits = [RetrievedChunk.from_stored(item) for item in stored]
        for rank, hit in enumerate(hits, start=1):
            hit.rank, hit.method = rank, "semantic"
        return hits

    def keyword_search(self, query: str, top_k: int, document_ids: list[int] | None = None,
                       categories: list[str] | None = None) -> list[RetrievedChunk]:
        self.bm25.refresh(self.store)
        hits = []
        for rank, (stored, score) in enumerate(self.bm25.search(query, top_k, document_ids, categories), start=1):
            hit = RetrievedChunk.from_stored(stored)
            hit.keyword_score, hit.rank, hit.method = score, rank, "keyword"
            hits.append(hit)
        self._fill_semantic_scores(query, hits)
        return hits

    def hybrid_search(self, query: str, top_k: int, document_ids: list[int] | None = None,
                      categories: list[str] | None = None, candidates: int | None = None) -> list[RetrievedChunk]:
        candidates = candidates or max(top_k * 4, 20)
        semantic = self.semantic_search(query, candidates, document_ids, categories)
        self.bm25.refresh(self.store)
        keyword = self.bm25.search(query, candidates, document_ids, categories)
        merged: dict[str, RetrievedChunk] = {}
        fused: dict[str, float] = {}
        for rank, hit in enumerate(semantic, start=1):
            merged[hit.chunk_id] = hit
            fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        for rank, (stored, score) in enumerate(keyword, start=1):
            hit = merged.setdefault(stored.chunk_id, RetrievedChunk.from_stored(stored))
            hit.keyword_score = score
            fused[stored.chunk_id] = fused.get(stored.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        ranked = sorted(merged.values(), key=lambda h: fused[h.chunk_id], reverse=True)[:top_k]
        for rank, hit in enumerate(ranked, start=1):
            hit.fused_score, hit.rank, hit.method = round(fused[hit.chunk_id], 5), rank, "hybrid"
            hit.keyword_score = hit.keyword_score or 0.0
        self._fill_semantic_scores(query, ranked)
        return ranked

    def search(self, query: str, top_k: int, mode: str = "hybrid", document_ids: list[int] | None = None,
               categories: list[str] | None = None) -> list[RetrievedChunk]:
        named = [] if document_ids else self.named_documents(query)
        depth = max(top_k * 4, 20) if len(named) >= 2 else top_k
        if mode == "semantic":
            hits = self.semantic_search(query, depth, document_ids, categories)
        elif mode == "keyword":
            hits = self.keyword_search(query, depth, document_ids, categories)
        else:
            hits = self.hybrid_search(query, depth, document_ids, categories)
        return cover_named_documents(hits, named, top_k) if len(named) >= 2 else hits

    def named_documents(self, query: str) -> list[str]:
        """Keys of the indexed documents named in the question (e.g. 'stp60nf06'), in order of appearance."""
        self.bm25.refresh(self.store)
        tokens = tokenize(query)
        found = []
        for key in self.bm25.document_keys():
            parts = tokenize(key)  # 'acme-x1' -> ['acme', 'x1']: matched as a contiguous token sequence
            positions = [i for i in range(len(tokens) - len(parts) + 1) if parts and tokens[i:i + len(parts)] == parts]
            if positions:
                found.append((positions[0], key))
        return [key for _, key in sorted(found)]

    def _fill_semantic_scores(self, query: str, hits: list[RetrievedChunk]) -> None:
        """Cosine similarity for hits found by BM25 only (vectors are normalized: dot product = cosine)."""
        missing = [hit.chunk_id for hit in hits if hit.semantic_score is None]
        if not missing:
            return
        query_vector = self.embedder.embed_query(query)
        vectors = self.store.get_embeddings(missing)
        for hit in hits:
            if hit.semantic_score is None and hit.chunk_id in vectors:
                hit.semantic_score = round(sum(a * b for a, b in zip(query_vector, vectors[hit.chunk_id], strict=True)), 4)


def cover_named_documents(ranked: list[RetrievedChunk], named: list[str], top_k: int) -> list[RetrievedChunk]:
    """Top-k that keeps the best top_k // len(named) chunks (at least 1) of each named document, then fills the
    remaining slots in rank order. The original ranking order is preserved and ranks are renumbered."""
    quota = max(1, top_k // len(named))
    chosen: list[RetrievedChunk] = []
    for key in named:
        chosen += [hit for hit in ranked if hit.document_key.lower() == key][:quota]
    chosen = chosen[:top_k]
    picked = {hit.chunk_id for hit in chosen}
    chosen += [hit for hit in ranked if hit.chunk_id not in picked][: top_k - len(chosen)]
    order = {hit.chunk_id: index for index, hit in enumerate(ranked)}
    result = sorted(chosen, key=lambda hit: order[hit.chunk_id])
    for rank, hit in enumerate(result, start=1):
        hit.rank = rank
    return result
