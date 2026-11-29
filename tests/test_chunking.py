import re

import pytest

from enterprise_rag.chunking import TokenAwareChunker
from enterprise_rag.providers import Document


class OffsetTokenizer:
    """Small fast-tokenizer stand-in for deterministic boundary tests."""

    is_fast = True

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(match.start(), match.end())
                                   for match in re.finditer(r"\w+|[^\w\s]", text)]}

    def encode(self, text, **kwargs):
        count = len(self(text)["offset_mapping"])
        return [0] * (count + (2 if kwargs.get("add_special_tokens") else 0))


def test_chunks_preserve_every_character_with_overlap_and_metadata():
    content = "  " + " ".join(f"word{i}" for i in range(450)) + "  \n"
    doc = Document("d1", "confluence", "A useful title", content)
    chunks = TokenAwareChunker(OffsetTokenizer(), 256).split(doc)
    assert [chunk.token_start for chunk in chunks] == [0, 170, 340]
    assert [chunk.token_end for chunk in chunks] == [200, 370, 450]
    assert [chunk.chunk_id for chunk in chunks] == ["d1#0", "d1#1", "d1#2"]
    assert chunks[0].char_start == 0
    assert chunks[-1].char_end == len(content)
    assert all(chunk.title in chunk.embedding_text for chunk in chunks)
    assert all(chunk.embedding_token_count <= 256 for chunk in chunks)
    assert all(chunk.source_type == "confluence" for chunk in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert right.char_start < left.char_end
    assert all(doc.content[chunk.char_start:chunk.char_end] == chunk.content for chunk in chunks)


def test_long_title_shrinks_chunks_without_dropping_content():
    doc = Document("d2", "jira", " ".join(f"title{i}" for i in range(80)),
                   " ".join(f"body{i}" for i in range(300)))
    chunks = TokenAwareChunker(OffsetTokenizer(), 256).split(doc)
    assert chunks[0].token_end < 200
    assert chunks[-1].token_end == 300
    assert max(chunk.embedding_token_count for chunk in chunks) <= 256
    assert all(b.char_start <= a.char_end for a, b in zip(chunks, chunks[1:]))


def test_impossible_title_fails_instead_of_truncating():
    doc = Document("d3", "jira", " ".join("title" for _ in range(255)), "body")
    with pytest.raises(ValueError, match="exceed the embedding limit"):
        TokenAwareChunker(OffsetTokenizer(), 256).split(doc)


def test_whitespace_content_is_preserved():
    doc = Document("d4", "jira", "Title", "  \n ")
    chunks = TokenAwareChunker(OffsetTokenizer(), 256).split(doc)
    assert len(chunks) == 1
    assert chunks[0].content == doc.content
    assert (chunks[0].token_start, chunks[0].token_end) == (0, 0)
