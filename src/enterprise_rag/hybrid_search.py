"""PostgreSQL lexical chunk search and reciprocal-rank fusion with V5 vectors.

This reuses document_chunks and its existing embeddings. The only schema
addition is a GIN expression index for PostgreSQL full-text search. PostgreSQL
ts_rank_cd is not Azure BM25 or semantic ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence
import os
import re

from .chunk_search import ChunkSearchHit, PgvectorChunkSearch
from .providers import connect_local_postgres


Strategy = Literal["vector", "lexical", "hybrid"]


@dataclass(frozen=True)
class RetrievalTrace:
    chunk_id: str
    doc_id: str
    final_rank: int
    vector_rank: int | None
    lexical_rank: int | None
    vector_similarity: float | None
    lexical_score: float | None
    rrf_score: float | None


class PgvectorHybridSearch:
    """Configurable semantic, lexical, or equal-weight RRF top-k retrieval."""

    INDEX_NAME = "document_chunks_english_fts_idx"
    FTS_EXPR = "to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))"

    def __init__(self, dsn: str, semantic: PgvectorChunkSearch, *,
                 strategy: Strategy = "vector", candidate_limit: int = 20,
                 rrf_k: int = 60):
        if strategy not in {"vector", "lexical", "hybrid"}:
            raise ValueError(f"Unsupported retrieval strategy: {strategy}")
        if not 5 <= candidate_limit <= 100 or rrf_k < 1:
            raise ValueError("Candidate limit must be 5..100 and RRF k positive")
        self.semantic = semantic
        self.strategy = strategy
        self.candidate_limit = candidate_limit
        self.rrf_k = rrf_k
        self.db = connect_local_postgres(dsn)
        self.last_trace: tuple[RetrievalTrace, ...] = ()
        try:
            cursor = self.db.cursor()
            cursor.execute(
                f"CREATE INDEX IF NOT EXISTS {self.INDEX_NAME} "
                f"ON document_chunks USING GIN ({self.FTS_EXPR})")
            self.db.commit()
        except Exception:
            self.db.rollback()
            self.db.close()
            raise

    def close(self) -> None:
        self.db.close()

    @staticmethod
    def _or_query(question: str) -> str:
        # OR lets a chunk match part of a natural-language question. English
        # stopword removal and stemming remain PostgreSQL's responsibility.
        stopwords = {"a", "an", "and", "are", "does", "for", "from", "how", "if",
                     "in", "is", "of", "or", "should", "the", "to", "what", "when",
                     "which", "who", "with"}
        terms = [term for term in re.findall(r"[A-Za-z0-9_]+", question.lower())
                 if term not in stopwords][:32]
        if not terms:
            raise ValueError("A lexical query needs at least one search term")
        return " OR ".join(terms)

    def lexical_candidates(self, question: str, *, limit: int) -> list[tuple[ChunkSearchHit, float]]:
        if limit < 1 or limit > 100:
            raise ValueError("Invalid lexical candidate limit")
        query = self._or_query(question)
        cursor = self.db.cursor()
        cursor.execute(f"""WITH q AS (SELECT websearch_to_tsquery('english', %s) AS tsq)
            SELECT doc_id, chunk_id, source_type, title, content,
                ts_rank_cd({self.FTS_EXPR}, q.tsq) AS lexical_score,
                chunk_index, token_start, token_end, char_start, char_end
            FROM document_chunks CROSS JOIN q
            WHERE {self.FTS_EXPR} @@ q.tsq
            ORDER BY lexical_score DESC, chunk_id ASC LIMIT %s""", (query, limit))
        result = []
        for row in cursor.fetchall():
            score = float(row[5])
            # The inherited distance orders parents for V8; lexical ranking
            # is monotonic here while the raw FTS score remains in trace.
            distance = 1 - score / (1 + score)
            result.append((ChunkSearchHit(*row[:5], distance, *row[6:]), score))
        return result

    def search(self, question: str, vector: Sequence[float] | None, *, limit: int = 5) -> list[ChunkSearchHit]:
        if limit < 1 or limit > self.candidate_limit:
            raise ValueError("Requested result limit exceeds candidate limit")
        if self.strategy in {"vector", "hybrid"} and vector is None:
            raise ValueError("Vector or hybrid strategy requires a query embedding")
        vectors = (self.semantic.search(vector, limit=self.candidate_limit)
                   if self.strategy in {"vector", "hybrid"} else [])
        lexical = (self.lexical_candidates(question, limit=self.candidate_limit)
                   if self.strategy in {"lexical", "hybrid"} else [])
        vector_by_id = {hit.chunk_id: (rank, hit) for rank, hit in enumerate(vectors, 1)}
        lexical_by_id = {hit.chunk_id: (rank, hit, score)
                         for rank, (hit, score) in enumerate(lexical, 1)}
        if self.strategy == "vector":
            selected = vectors[:limit]
        elif self.strategy == "lexical":
            selected = [hit for hit, _ in lexical[:limit]]
        else:
            all_ids = set(vector_by_id) | set(lexical_by_id)
            ranked = sorted(all_ids, key=lambda chunk_id: (
                -(1 / (self.rrf_k + vector_by_id[chunk_id][0]) if chunk_id in vector_by_id else 0)
                - (1 / (self.rrf_k + lexical_by_id[chunk_id][0]) if chunk_id in lexical_by_id else 0),
                min(vector_by_id[chunk_id][0] if chunk_id in vector_by_id else 10**9,
                    lexical_by_id[chunk_id][0] if chunk_id in lexical_by_id else 10**9),
                chunk_id))[:limit]
            selected = []
            for chunk_id in ranked:
                score = ((1 / (self.rrf_k + vector_by_id[chunk_id][0]) if chunk_id in vector_by_id else 0)
                         + (1 / (self.rrf_k + lexical_by_id[chunk_id][0]) if chunk_id in lexical_by_id else 0))
                source = (vector_by_id[chunk_id][1] if chunk_id in vector_by_id
                          else lexical_by_id[chunk_id][1])
                selected.append(ChunkSearchHit(
                    source.doc_id, source.chunk_id, source.source_type, source.title,
                    source.content, 1 - score, source.chunk_index, source.token_start,
                    source.token_end, source.char_start, source.char_end))
        self.last_trace = tuple(RetrievalTrace(
            hit.chunk_id, hit.doc_id, rank,
            vector_by_id[hit.chunk_id][0] if hit.chunk_id in vector_by_id else None,
            lexical_by_id[hit.chunk_id][0] if hit.chunk_id in lexical_by_id else None,
            1 - vector_by_id[hit.chunk_id][1].distance if hit.chunk_id in vector_by_id else None,
            lexical_by_id[hit.chunk_id][2] if hit.chunk_id in lexical_by_id else None,
            ((1 / (self.rrf_k + vector_by_id[hit.chunk_id][0]) if hit.chunk_id in vector_by_id else 0)
             + (1 / (self.rrf_k + lexical_by_id[hit.chunk_id][0]) if hit.chunk_id in lexical_by_id else 0))
            if self.strategy == "hybrid" else None,
        ) for rank, hit in enumerate(selected, 1))
        return selected


def configured_chunk_search(dsn: str, semantic: PgvectorChunkSearch,
                            environ: dict[str, str] | None = None) -> PgvectorHybridSearch:
    """Opt-in chunk retrieval configuration; existing application default is untouched."""
    env = os.environ if environ is None else environ
    return PgvectorHybridSearch(
        dsn, semantic,
        strategy=env.get("RAG_CHUNK_RETRIEVAL_STRATEGY", "vector"),
        candidate_limit=int(env.get("RAG_CHUNK_CANDIDATE_LIMIT", "20")),
        rrf_k=int(env.get("RAG_RRF_K", "60")),
    )
