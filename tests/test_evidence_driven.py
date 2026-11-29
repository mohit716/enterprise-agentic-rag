import json
from unittest.mock import Mock

from enterprise_rag.evidence_driven import (
    EvidenceDrivenRAG, _assessment_from_json, _first_json_object,
)
from enterprise_rag.providers import GenerationMetadata
from test_agentic import FakeTools, response


def assessment(supported: bool, *, query: str = "focused missing fact") -> str:
    return json.dumps({"requirements": [{"name": "requested fact", "supported": supported}],
                       "follow_up_query": "" if supported else query})


def answer_model() -> Mock:
    model = Mock()
    model.answer.return_value = "Supported answer. [S1]"
    model.last_generation = GenerationMetadata("r", "completed", None,
                                               100, 0, 20, 0, 120, .1)
    return model


def test_assessment_schema_rejects_unstructured_or_missing_requirements():
    assert _assessment_from_json({"sufficient": True}).status == "error"
    result = _assessment_from_json({"requirements": [
        {"name": "one", "supported": True},
        {"name": "two", "supported": False}],
        "follow_up_query": "two"})
    assert result.status == "partial"
    assert result.missing == ("two",)
    assert _first_json_object('{"requirements": []}\nExtra note') == {"requirements": []}


def test_sufficient_fast_path_generates_with_validated_citation():
    tools = FakeTools()
    client = Mock()
    client.responses.create.return_value = response(assessment(True))
    model = answer_model()
    row = EvidenceDrivenRAG(tools, model, client, "gpt-6-luna").run("Question?")
    assert row["answer_status"] == "sufficient"
    assert row["citation_validity"] == "valid"
    assert row["answer"] == "Supported answer. [source-original]"
    assert row["escalated"] is False
    assert len(row["model_calls"]) == 2
    assert len(tools.queries) == 1


def test_missing_evidence_reuses_initial_retrieval_and_recovers():
    tools = FakeTools()
    client = Mock()
    client.responses.create.side_effect = [
        response(assessment(False, query="new exact source term")),
        response(assessment(True)),
        response("Recovered answer. [S1]"),
        response(json.dumps({"complete": True, "missing_supported": [],
                             "missing_evidence": []})),
    ]
    row = EvidenceDrivenRAG(tools, answer_model(), client, "gpt-6-luna").run(
        "What is the source fact?")
    assert row["status"] == "complete", row
    assert row["escalated"] is True
    assert row["answer"] == "Recovered answer. [source-original]"
    assert row["retrieval_rounds"] == 2
    assert row["tool_calls"] == 2
    assert len(tools.queries) == 2
    assert tools.queries[0][0] != tools.queries[1][0]


def test_unanswerable_question_abstains_without_generation_or_hallucinated_citation():
    tools = FakeTools()
    client = Mock()
    client.responses.create.side_effect = [
        response(assessment(False)),
        response(assessment(False, query="focused missing fact")),
    ]
    model = answer_model()
    row = EvidenceDrivenRAG(tools, model, client, "gpt-6-luna").run("Question?")
    assert row["answer_status"] == "insufficient_evidence", row
    assert row["status"] == "insufficient"
    assert row["cited_ids"] == []
    assert "could not find evidence" in row["answer"]
    model.answer.assert_not_called()


def test_partially_supported_question_keeps_supported_answer_and_partial_status():
    tools = FakeTools()
    client = Mock()
    partial = json.dumps({"requirements": [
        {"name": "known fact", "supported": True},
        {"name": "missing fact", "supported": False}],
        "follow_up_query": "focused missing fact"})
    client.responses.create.side_effect = [
        response(partial), response(partial),
        response("The known fact is supported; the other fact is unknown. [S1]"),
        response(json.dumps({"complete": False, "missing_supported": [],
                             "missing_evidence": ["missing fact"]})),
    ]
    row = EvidenceDrivenRAG(tools, answer_model(), client, "gpt-6-luna").run("Question?")
    assert row["initial_evidence_status"] == "partial"
    assert row["answer_status"] == "partial"
    assert row["status"] == "partial"
    assert row["citation_validity"] == "valid"


def test_assessment_error_does_not_generate_answer():
    tools = FakeTools()
    client = Mock()
    client.responses.create.return_value = response("", status="incomplete",
                                                    reason="max_output_tokens")
    model = answer_model()
    row = EvidenceDrivenRAG(tools, model, client, "gpt-6-luna").run("Question?")
    assert row["answer_status"] == "error"
    assert row["termination_reason"] == "evidence_assessment_error"
    model.answer.assert_not_called()
