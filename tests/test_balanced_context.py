import pytest

from enterprise_rag.balanced_context import assemble_balanced_context
from enterprise_rag.chunk_search import ChunkSearchHit
from enterprise_rag.context_expansion import IndexedSpan
from enterprise_rag.providers import Document, answer_citations


def source():
    docs = {key: Document(key, "confluence", "T", "0123456789ABCDEFGHIJ")
            for key in ("a", "b")}
    chunks = {key: [IndexedSpan(key, f"{key}#{i}", i, i * 4, i * 4 + 6,
                                i * 4, i * 4 + 6) for i in range(4)]
              for key in docs}
    # Both parents have multiple seed chunks. The strongest B hit makes B rank 1.
    selected = [("b", 0, 0.1), ("a", 0, 0.2), ("a", 2, 0.3),
                ("b", 2, 0.4), ("a", 3, 0.5)]
    seeds = [ChunkSearchHit(key, f"{key}#{index}", "confluence", "T",
                           docs[key].content[index * 4:index * 4 + 6], distance,
                           index, index * 4, index * 4 + 6, index * 4, index * 4 + 6)
             for key, index, distance in selected]
    return docs, chunks, seeds


def assemble(budget):
    docs, chunks, seeds = source()
    return assemble_balanced_context(
        seeds, budget_tokens=budget, count_tokens=len,
        get_document=docs.get, get_chunks=chunks.get, max_chars_per_hit=100)


def test_every_seed_parent_is_reserved_before_surplus_allocation():
    result = assemble(70)
    assert [item.doc_id for item in result.allocations] == ["b", "a"]
    assert [item.rank for item in result.allocations] == [1, 2]
    assert all(item.allocated_tokens > 0 for item in result.allocations)
    assert all(item.reserved_tokens == 35 for item in result.allocations)
    assert result.context_tokens <= 70
    assert answer_citations("Both [a] and [b]", result.hits) == ["a", "b"]


def test_overlap_deduplicates_and_excluded_source_gaps_are_reported():
    result = assemble(70)
    docs, _, _ = source()
    for parent in ("a", "b"):
        intervals = sorted((hit.char_start, hit.char_end) for hit in result.hits if hit.doc_id == parent)
        assert all(left[1] < right[0] for left, right in zip(intervals, intervals[1:]))
        assert all(hit.content == docs[parent].content[hit.char_start:hit.char_end]
                   for hit in result.hits if hit.doc_id == parent)
        allocation = next(item for item in result.allocations if item.doc_id == parent)
        assert allocation.included_chars + allocation.excluded_chars == len(docs[parent].content)
    assert result.excluded
    assert all(item.reason == "context_token_budget" for item in result.excluded)


def test_seed_content_over_budget_fails_explicitly():
    with pytest.raises(ValueError, match="over budget"):
        assemble(10)
