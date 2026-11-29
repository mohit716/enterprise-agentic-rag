import json
from unittest.mock import Mock

from enterprise_rag.adaptive import (
    AdaptiveRAG, EvidenceAwareAgenticRAG, deterministic_route,
    equivalent_query, llm_route,
)
from enterprise_rag.agentic import AgentLimits
from enterprise_rag.providers import GenerationMetadata
from test_agentic import FakeTools, response


def test_deterministic_router_sends_direct_and_multipart_questions_to_expected_paths():
    assert deterministic_route("What is the rollback threshold?").route == "conventional"
    assert deterministic_route("Compare the technical and billing requirements.").route == "agentic"
    assert deterministic_route("What SDK retry and timeout settings are required?").route == "conventional"
    assert deterministic_route("What does resume_token do after a disconnect?").route == "agentic"
    assert deterministic_route("What latency, throughput, quality, and stability gates apply?").route == "agentic"
    assert deterministic_route("What does /v1/generate return when X-Trace-Token is too long?").route == "conventional"


def test_equivalent_queries_ignore_order_case_and_punctuation():
    assert equivalent_query("GPU quota, account burst", ["Account burst GPU quota?"])
    assert not equivalent_query("GPU quota account burst", ["SRE rollback procedure"])


def test_llm_router_reports_overhead_and_falls_back_on_incomplete_response():
    client = Mock()
    client.responses.create.return_value = response(
        json.dumps({"route": "agentic", "reason": "needs two sources"}))
    decision = llm_route("What are the requirements?", client, "gpt-6-luna")
    assert decision.route == "agentic"
    assert decision.model_calls[0]["input_tokens"] == 100
    assert decision.latency_seconds >= 0
    client.responses.create.return_value = response("", status="incomplete", reason="max_output_tokens")
    fallback = llm_route("What is the rollback threshold?", client, "gpt-6-luna")
    assert fallback.route == "conventional"
    assert fallback.error == "incomplete"


def test_v12_assessment_ignores_optional_gaps_and_completes():
    client = Mock()
    client.responses.create.side_effect = [
        response(json.dumps({"requirements": ["rollback threshold"],
                             "subqueries": ["X-Trace-Token rollback threshold"]})),
        response(json.dumps({"sufficient": True, "required_missing": [],
                             "optional_missing": ["unasked billing detail"],
                             "follow_up_query": ""})),
        response("The threshold is supported. [S1]"),
        response(json.dumps({"complete": True, "missing_supported": [],
                             "missing_evidence": []})),
    ]
    tools = FakeTools()
    result = EvidenceAwareAgenticRAG(tools, client, "gpt-6-luna").run(
        "What is the X-Trace-Token rollback threshold?")
    assert result["status"] == "complete"
    assert result["retrieval_rounds"] == 1
    assert result["assessment"]["optional_missing"] == ["unasked billing detail"]
    assert "X-Trace-Token" in tools.queries[0][0]


def test_v12_does_not_mark_a_verified_answer_partial_for_an_unnamed_gap():
    client = Mock()
    client.responses.create.side_effect = [
        response(json.dumps({"requirements": ["answer"], "subqueries": ["focused"]})),
        response(json.dumps({"sufficient": False, "required_missing": [],
                             "optional_missing": [], "follow_up_query": ""})),
        response("Supported answer. [S1]"),
        response(json.dumps({"complete": True, "missing_supported": [],
                             "missing_evidence": []})),
    ]
    row = EvidenceAwareAgenticRAG(FakeTools(), client, "gpt-6-luna").run("Question?")
    assert row["status"] == "complete"
    assert row["retrieval_rounds"] == 1


def test_v12_reformulation_preserves_identifiers_and_avoids_repeated_query():
    agent = EvidenceAwareAgenticRAG(FakeTools(), Mock(), "gpt-6-luna",
                                    AgentLimits())
    state = {"started": __import__("time").perf_counter(),
             "question": "How does X-Trace-Token affect /v1/generate?",
             "assessment": {"missing": ["rollback behavior"],
                            "follow_up_query": "rollback behavior"},
             "searched_queries": ["How does X-Trace-Token affect /v1/generate?"]}
    update = agent._reformulate(state)
    assert "X-Trace-Token" in update["pending_queries"][0]
    assert "/v1/generate" in update["pending_queries"][0]
    state["searched_queries"].append(update["pending_queries"][0].upper())
    assert agent._reformulate(state)["pending_queries"] == []


def test_adaptive_conventional_path_records_route_and_generation():
    tools = FakeTools()
    conventional = Mock()
    conventional.answer.return_value = "Supported [source-original]"
    conventional.last_generation = GenerationMetadata("r1", "completed", None,
                                                      100, 0, 20, 0, 120, 0.2)
    agent = EvidenceAwareAgenticRAG(tools, Mock(), "gpt-6-luna")
    result = AdaptiveRAG(tools, conventional, agent, Mock(), "gpt-6-luna").run(
        "What is the rollback threshold?")
    assert result["route"] == "conventional"
    assert result["routing_mode"] == "deterministic"
    assert result["routing_latency_seconds"] >= 0


def test_adaptive_escalates_explicit_insufficient_evidence_without_losing_cost():
    tools = FakeTools()
    conventional = Mock()
    conventional.answer.return_value = "The supplied documents do not specify this. [source-original]"
    conventional.last_generation = GenerationMetadata("r1", "completed", None,
                                                      100, 0, 20, 0, 120, 0.2)
    client = Mock()
    client.responses.create.side_effect = [
        response(json.dumps({"requirements": ["answer"], "subqueries": ["focused"]})),
        response(json.dumps({"sufficient": True, "required_missing": [],
                             "optional_missing": [], "follow_up_query": ""})),
        response("Supported answer. [S1]"),
        response(json.dumps({"complete": True, "missing_supported": [],
                             "missing_evidence": []})),
    ]
    agent = EvidenceAwareAgenticRAG(tools, client, "gpt-6-luna")
    row = AdaptiveRAG(tools, conventional, agent, client, "gpt-6-luna").run(
        "What is the rollback threshold?")
    assert row["route"] == "agentic"
    assert row["route_reason"] == "conventional_insufficient_evidence"
    assert len(row["model_calls"]) == 5
    assert row["tool_calls"] == 2


def test_adaptive_recognizes_plain_document_abstention():
    row = {"status": "complete", "citation_validity": "valid",
           "answer": "The documents do not say how this works. [source-original]"}
    assert AdaptiveRAG._needs_evidence_escalation(row)
    row["answer"] = "The documents do not specifically describe that behavior."
    assert AdaptiveRAG._needs_evidence_escalation(row)
