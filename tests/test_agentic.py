import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from enterprise_rag.agentic import (
    AgentLimits, BoundedAgenticRAG, _select_seeds, alias_hits,
    configured_agent_limits, resolve_alias_citations,
)
from enterprise_rag.balanced_context import BalancedSelection, ParentAllocation
from enterprise_rag.chunk_search import ChunkSearchHit
from enterprise_rag.context_expansion import ContextHit


def seed(index: int, doc_id: str = "source-original") -> ChunkSearchHit:
    return ChunkSearchHit(doc_id, f"{doc_id}#{index}", "fixture", "Title",
                          f"passage {index}", 0.1 + index / 100, index,
                          index * 10, index * 10 + 10, index * 10, index * 10 + 10)


def selection() -> BalancedSelection:
    hit = ContextHit("source-original", "source-original#balanced:0:20", "fixture",
                     "Title", "Evidence for the answer.", 0.1, 0, 20, (), (1,))
    allocation = ParentAllocation("source-original", 1, 0.9, (1,), 6000, 50,
                                  20, 0, ("source-original#0",))
    return BalancedSelection((hit,), (), (allocation,), 50, 6000)


class FakeTools:
    def __init__(self):
        self.queries = []

    def search(self, question, strategy):
        self.queries.append((question, strategy))
        return [seed(i) for i in range(5)], []

    def assemble(self, seeds, budget_tokens):
        assert len(seeds) == 5 and budget_tokens == 6000
        return selection()


def response(text, tokens=30, status="completed", reason=None):
    return SimpleNamespace(
        id=f"resp-{tokens}", status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        output_text=text,
        usage=SimpleNamespace(input_tokens=100, output_tokens=tokens,
                              total_tokens=100 + tokens,
                              input_tokens_details=SimpleNamespace(cached_tokens=0),
                              output_tokens_details=SimpleNamespace(reasoning_tokens=0)),
    )


def test_alias_mapping_preserves_original_citation_identity():
    hits, aliases = alias_hits(selection())
    assert aliases == {"S1": "source-original"}
    assert resolve_alias_citations("Supported [S1]", hits, aliases) == (
        "Supported [source-original]", ["source-original"])
    with pytest.raises(ValueError, match="absent from retrieval"):
        resolve_alias_citations("Unsupported [S9]", hits, aliases)


def test_agent_limits_are_configurable_and_validated():
    limits = configured_agent_limits({"RAG_AGENT_MAX_ADDITIONAL_ITERATIONS": "1",
                                      "RAG_AGENT_MAX_LLM_CALLS": "5"})
    assert limits.max_additional_retrieval_iterations == 1
    assert limits.max_llm_calls == 5
    with pytest.raises(ValueError, match="Invalid bounded-agent limits"):
        configured_agent_limits({"RAG_AGENT_MAX_CONTEXT_TOKENS": "0"})


def test_round_robin_prefers_newest_query_without_duplicate_chunks():
    old = {"query": "old", "hits": [seed(i) for i in range(5)]}
    new = {"query": "new", "hits": [seed(4), seed(3), seed(2), seed(1), seed(0)]}
    assert [hit.chunk_index for hit in _select_seeds([old, new])] == [4, 0, 3, 1, 2]


def test_langgraph_completes_and_validates_short_citations():
    client = Mock()
    client.responses.create.side_effect = [
        response(json.dumps({"requirements": ["answer"], "subqueries": ["focused query"]})),
        response(json.dumps({"sufficient": True, "missing": [], "follow_up_query": ""})),
        response("The answer is supported. [S1]"),
        response(json.dumps({"complete": True, "missing_supported": [], "missing_evidence": []})),
    ]
    tools = FakeTools()
    result = BoundedAgenticRAG(tools, client, "gpt-6-luna").run("Question?", "hybrid")
    assert result["status"] == "complete", result
    assert result["answer"] == "The answer is supported. [source-original]"
    assert result["citation_validity"] == "valid"
    assert result["retrieval_rounds"] == 1 and result["tool_calls"] == 1
    assert len(result["model_calls"]) == 4
    assert tools.queries == [("focused query", "hybrid")]


def test_langgraph_stops_after_two_additional_retrieval_rounds():
    client = Mock()
    client.responses.create.side_effect = [
        response(json.dumps({"requirements": ["missing detail"], "subqueries": ["first"]})),
        response(json.dumps({"sufficient": False, "missing": ["detail"],
                             "follow_up_query": "second"})),
        response(json.dumps({"sufficient": False, "missing": ["detail"],
                             "follow_up_query": "third"})),
        response(json.dumps({"sufficient": False, "missing": ["detail"],
                             "follow_up_query": "fourth"})),
        response("Supported portion only. [S1]"),
        response(json.dumps({"complete": False, "missing_supported": [],
                             "missing_evidence": ["detail"]})),
    ]
    tools = FakeTools()
    result = BoundedAgenticRAG(tools, client, "gpt-6-luna").run("Question?", "vector")
    assert result["retrieval_rounds"] == 3
    assert result["tool_calls"] == 3
    assert [q for q, _ in tools.queries] == ["first", "second", "third"]
    assert result["status"] == "partial"
    assert result["termination_reason"] == "insufficient_evidence"


def test_langgraph_marks_incomplete_generation_as_partial():
    client = Mock()
    client.responses.create.side_effect = [
        response(json.dumps({"requirements": ["answer"], "subqueries": ["focused"]})),
        response(json.dumps({"sufficient": True, "missing": [], "follow_up_query": ""})),
        response("Partial [S1]", tokens=2048, status="incomplete", reason="max_output_tokens"),
    ]
    result = BoundedAgenticRAG(FakeTools(), client, "gpt-6-luna").run("Question?")
    assert result["status"] == "partial"
    assert result["termination_reason"] == "response_incomplete:max_output_tokens"
    assert result["answer"] == "Partial [source-original]"
    assert len(result["model_calls"]) == 3


def test_langgraph_honors_llm_call_limit_without_unverified_success():
    client = Mock()
    client.responses.create.side_effect = [
        response(json.dumps({"requirements": ["answer"], "subqueries": ["focused"]})),
        response("Supported portion. [S1]"),
    ]
    limits = AgentLimits(max_llm_calls=2)
    result = BoundedAgenticRAG(FakeTools(), client, "gpt-6-luna", limits).run("Question?")
    assert len(result["model_calls"]) == 2
    assert result["status"] == "partial"
    assert result["termination_reason"] != "evidence_verified"


def test_langgraph_caps_every_api_response_by_configured_output_limit():
    client = Mock()
    client.responses.create.side_effect = [
        response(json.dumps({"requirements": ["answer"], "subqueries": ["focused"]})),
        response(json.dumps({"sufficient": True, "missing": [], "follow_up_query": ""})),
        response("Supported answer. [S1]"),
        response(json.dumps({"complete": True, "missing_supported": [], "missing_evidence": []})),
    ]
    result = BoundedAgenticRAG(FakeTools(), client, "gpt-6-luna",
                               AgentLimits(max_output_tokens=128)).run("Question?")
    assert result["status"] == "complete"
    assert all(call.kwargs["max_output_tokens"] <= 128
               for call in client.responses.create.call_args_list)
