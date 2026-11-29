from enterprise_rag.chunk_search import ChunkSearchHit
from enterprise_rag.context_expansion import IndexedSpan, expand_context
from enterprise_rag.providers import Document, answer_citations


def fixture():
    doc = Document("doc-a", "confluence", "Title", "0123456789ABCDEFGHIJ")
    chunks = [IndexedSpan("doc-a", f"doc-a#{i}", i, i * 4, i * 4 + 6,
                          i * 4, i * 4 + 6) for i in range(4)]
    seeds = [ChunkSearchHit("doc-a", "doc-a#1", "confluence", "Title", "456789",
                           0.1, 1, 4, 10, 4, 10),
             ChunkSearchHit("doc-a", "doc-a#2", "confluence", "Title", "89ABCD",
                           0.2, 2, 8, 14, 8, 14)]
    return doc, chunks, seeds


def select(strategy, budget=100, max_chars=100):
    doc, chunks, seeds = fixture()
    return expand_context(
        seeds, strategy=strategy, budget_tokens=budget,
        count_tokens=lambda text: len(text), get_document=lambda doc_id: doc,
        get_chunks=lambda doc_id: chunks, max_chars_per_hit=max_chars,
    )


def test_neighbor_context_merges_overlaps_and_preserves_positions():
    result = select("neighbor1")
    assert len(result.hits) == 1
    assert result.hits[0].content == "0123456789ABCDEFGH"
    assert (result.hits[0].char_start, result.hits[0].char_end) == (0, 18)
    assert [item.chunk_id for item in result.hits[0].indexed_spans] == [
        "doc-a#0", "doc-a#1", "doc-a#2", "doc-a#3"]
    assert result.hits[0].seed_ranks == (1, 2)
    assert answer_citations("Supported [doc-a]", result.hits) == ["doc-a"]


def test_parent_context_uses_original_content_once_and_partitions_for_hit_cap():
    result = select("parent", max_chars=12)
    assert [(hit.char_start, hit.char_end) for hit in result.hits] == [(0, 12), (12, 20)]
    assert "".join(hit.content for hit in result.hits) == "0123456789ABCDEFGHIJ"


def test_budget_exclusions_are_explicit_and_never_truncate_admitted_spans():
    result = select("parent", budget=30, max_chars=12)
    assert len(result.hits) == 1
    assert result.hits[0].content == "0123456789AB"
    assert [(item.char_start, item.char_end, item.reason) for item in result.excluded] == [
        (12, 20, "context_token_budget")]


def test_control_returns_original_seed_order_and_checks_budget():
    doc, chunks, seeds = fixture()
    result = select("control")
    assert result.hits == tuple(seeds)
    assert result.excluded == ()
