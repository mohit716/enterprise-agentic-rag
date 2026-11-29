import pytest

from enterprise_rag.chunk_search import ChunkSearchHit
from enterprise_rag.hybrid_search import PgvectorHybridSearch


def hit(name, distance):
    return ChunkSearchHit(name, f"{name}#0", "jira", name, name,
                          distance, 0, 0, 1, 0, 1)


class Semantic:
    def search(self, vector, *, limit):
        assert vector == [1.0]
        return [hit("a", 0.1), hit("b", 0.2)]


def fixture(strategy):
    search = PgvectorHybridSearch.__new__(PgvectorHybridSearch)
    search.semantic = Semantic()
    search.strategy = strategy
    search.candidate_limit = 5
    search.rrf_k = 60
    search.last_trace = ()
    search.lexical_candidates = lambda question, *, limit: [(hit("b", 0.4), 0.8),
                                                            (hit("c", 0.5), 0.5)]
    return search


def test_rrf_promotes_agreement_and_keeps_original_chunk_identity():
    search = fixture("hybrid")
    result = search.search("question", [1.0], limit=3)
    assert [item.chunk_id for item in result] == ["b#0", "a#0", "c#0"]
    assert search.last_trace[0].vector_rank == 2
    assert search.last_trace[0].lexical_rank == 1
    assert search.last_trace[0].rrf_score > search.last_trace[1].rrf_score


def test_lexical_strategy_does_not_require_embedding():
    search = fixture("lexical")
    assert [item.doc_id for item in search.search("question", None, limit=2)] == ["b", "c"]
    assert search.last_trace[0].vector_rank is None
    assert search.last_trace[0].lexical_score == 0.8


def test_vector_strategy_keeps_existing_order():
    search = fixture("vector")
    assert [item.doc_id for item in search.search("question", [1.0], limit=2)] == ["a", "b"]
    assert search.last_trace[0].lexical_rank is None


def test_natural_question_uses_disjunction_without_operator_collision():
    assert PgvectorHybridSearch._or_query("What is the quota or rate limit for SUP-1843?") == (
        "quota OR rate OR limit OR sup OR 1843")
    with pytest.raises(ValueError, match="search term"):
        PgvectorHybridSearch._or_query("and or the")
