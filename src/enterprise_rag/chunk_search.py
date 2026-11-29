"""Isolated pgvector index for positioned document chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .chunking import DocumentChunk
from .providers import SearchHit, _vector_text, connect_local_postgres, validate_vectors


@dataclass(frozen=True)
class ChunkSearchHit(SearchHit):
    chunk_index: int
    token_start: int
    token_end: int
    char_start: int
    char_end: int


class PgvectorChunkSearch:
    def __init__(self, dsn: str, dimension: int):
        if dimension < 1:
            raise ValueError("Vector dimension must be positive")
        self.dimension = dimension
        self._db = connect_local_postgres(dsn)
        try:
            cursor = self._db.cursor()
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(f"""CREATE TABLE IF NOT EXISTS document_chunks (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                source_type TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
                token_start INTEGER NOT NULL CHECK (token_start >= 0),
                token_end INTEGER NOT NULL CHECK (token_end >= token_start),
                char_start INTEGER NOT NULL CHECK (char_start >= 0),
                char_end INTEGER NOT NULL CHECK (char_end > char_start),
                embedding_text TEXT NOT NULL,
                embedding_token_count INTEGER NOT NULL CHECK (embedding_token_count BETWEEN 1 AND 256),
                embedding VECTOR({dimension}) NOT NULL
            )""")
            cursor.execute("CREATE INDEX IF NOT EXISTS document_chunks_doc_id_idx ON document_chunks (doc_id)")
            cursor.execute("""SELECT atttypmod FROM pg_attribute
                WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'""")
            actual = cursor.fetchone()[0]
            if actual != dimension:
                raise ValueError(f"Index dimension {actual} differs from model dimension {dimension}")
            self._db.commit()
        except Exception:
            self._db.rollback()
            self._db.close()
            raise

    def close(self) -> None:
        self._db.close()

    def upsert(self, chunks: Sequence[DocumentChunk], vectors: Sequence[Sequence[float]]) -> None:
        validate_vectors(chunks, vectors, self.dimension)
        cursor = self._db.cursor()
        try:
            for chunk, vector in zip(chunks, vectors):
                cursor.execute("""INSERT INTO document_chunks
                    (chunk_id, doc_id, source_type, title, content, chunk_index,
                     token_start, token_end, char_start, char_end, embedding_text,
                     embedding_token_count, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                    doc_id=EXCLUDED.doc_id, source_type=EXCLUDED.source_type,
                    title=EXCLUDED.title, content=EXCLUDED.content,
                    chunk_index=EXCLUDED.chunk_index, token_start=EXCLUDED.token_start,
                    token_end=EXCLUDED.token_end, char_start=EXCLUDED.char_start,
                    char_end=EXCLUDED.char_end, embedding_text=EXCLUDED.embedding_text,
                    embedding_token_count=EXCLUDED.embedding_token_count,
                    embedding=EXCLUDED.embedding""",
                    (chunk.chunk_id, chunk.doc_id, chunk.source_type, chunk.title,
                     chunk.content, chunk.chunk_index, chunk.token_start, chunk.token_end,
                     chunk.char_start, chunk.char_end, chunk.embedding_text,
                     chunk.embedding_token_count, _vector_text(vector)))
            self._db.commit()
        except Exception:
            self._db.rollback()
            raise

    def search(self, vector: Sequence[float], *, limit: int = 5,
               source_type: str | None = None) -> list[ChunkSearchHit]:
        if len(vector) != self.dimension or limit < 1 or limit > 100:
            raise ValueError("Invalid query vector dimension or limit")
        cursor = self._db.cursor()
        text = _vector_text(vector)
        cursor.execute("""SELECT doc_id, chunk_id, source_type, title, content,
            embedding <=> %s::vector AS distance, chunk_index, token_start,
            token_end, char_start, char_end FROM document_chunks
            WHERE (%s::text IS NULL OR source_type = %s::text)
            ORDER BY embedding <=> %s::vector, chunk_id LIMIT %s""",
            (text, source_type, source_type, text, limit))
        return [ChunkSearchHit(*row[:5], float(row[5]), *row[6:]) for row in cursor.fetchall()]
