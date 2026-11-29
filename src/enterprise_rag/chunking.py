"""Lossless, tokenizer-bounded document chunks for the pinned embedding model."""

from __future__ import annotations

from dataclasses import dataclass

from .providers import Document


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    chunk_id: str
    source_type: str
    title: str
    content: str
    chunk_index: int
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    embedding_text: str
    embedding_token_count: int


class TokenAwareChunker:
    """Use source character offsets so tokenization never drops source text.

    chunk_size/overlap count body tokens. The complete title + body + special
    tokens is checked separately against the model's sequence limit. A chunk
    shrinks if that complete input would exceed the limit.
    """

    def __init__(self, tokenizer, max_model_tokens: int, *, chunk_size: int = 200,
                 overlap: int = 30):
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("A fast tokenizer with character offsets is required")
        if chunk_size < 1 or not 0 <= overlap < chunk_size or max_model_tokens < 3:
            raise ValueError("Invalid chunk size, overlap, or model token limit")
        self.tokenizer = tokenizer
        self.max_model_tokens = max_model_tokens
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _embedding_input(self, title: str, content: str) -> tuple[str, int]:
        text = f"{title}\n{content}" if title else content
        count = len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False))
        return text, count

    def split(self, document: Document) -> list[DocumentChunk]:
        offsets = self.tokenizer(
            document.content, add_special_tokens=False, truncation=False,
            return_offsets_mapping=True, verbose=False,
        )["offset_mapping"]
        token_count = len(offsets)
        chunks = []
        start = 0
        while True:
            end = min(start + self.chunk_size, token_count)
            char_start = 0 if start == 0 else offsets[start][0]
            while True:
                char_end = len(document.content) if end == token_count else offsets[end][0]
                if char_end <= char_start and token_count:
                    raise ValueError(f"Tokenizer offsets cannot form a nonempty chunk: {document.doc_id}")
                content = document.content[char_start:char_end]
                embedding_text, embedded_tokens = self._embedding_input(document.title, content)
                if embedded_tokens <= self.max_model_tokens:
                    break
                if end <= start + 1:
                    raise ValueError(f"Title and one content token exceed the embedding limit: {document.doc_id}")
                end -= 1
            index = len(chunks)
            chunks.append(DocumentChunk(
                doc_id=document.doc_id,
                chunk_id=f"{document.doc_id}#{index}",
                source_type=document.source_type,
                title=document.title,
                content=content,
                chunk_index=index,
                token_start=start,
                token_end=end,
                char_start=char_start,
                char_end=char_end,
                embedding_text=embedding_text,
                embedding_token_count=embedded_tokens,
            ))
            if end == token_count:
                break
            start = max(start + 1, end - self.overlap)

        covered = 0
        for chunk in chunks:
            if chunk.char_start > covered or document.content[chunk.char_start:chunk.char_end] != chunk.content:
                raise AssertionError(f"Document content was lost while chunking: {document.doc_id}")
            covered = max(covered, chunk.char_end)
        if covered != len(document.content):
            raise AssertionError(f"Document tail was lost while chunking: {document.doc_id}")
        return chunks
