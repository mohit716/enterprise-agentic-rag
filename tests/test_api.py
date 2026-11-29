"""EAR-9 unit, provider-mocked integration, and HTTP contract checks."""

from __future__ import annotations

from types import SimpleNamespace
import time

from fastapi.testclient import TestClient
import pytest

from enterprise_rag.api import create_app
from enterprise_rag.api_engine import APISettings, RAGEngine, _usage
from enterprise_rag.chunk_search import ChunkSearchHit
from enterprise_rag.providers import (AnswerGenerationStatusError, Document,
                                      GenerationMetadata, SearchHit)


DOC_ID = "dsid_e54ef48bae78474684a957cf613d47d5"
HIT = ChunkSearchHit(DOC_ID, f"{DOC_ID}#0", "runbook", "Perf canary",
                     "The canary measures latency.", 0.01, 0, 0, 8, 0, 28)
META = GenerationMetadata("resp_test", "completed", None, 100, 20, 30, 0, 130, 0.2)


class FakeTools:
    def __init__(self):
        self.storage = SimpleNamespace(_container=SimpleNamespace(exists=lambda: True),
                                       get=lambda doc_id: Document(doc_id, "runbook", "Perf canary", "Full source")
                                       if doc_id == DOC_ID else None)
        self.db = SimpleNamespace(cursor=lambda: SimpleNamespace(
            execute=lambda *args: None, fetchone=lambda: (12,)))
        self.closed = False

    def search(self, question, strategy):
        if question == "missing":
            return [], []
        return [HIT], [{"chunk_id": HIT.chunk_id, "doc_id": DOC_ID,
                        "rrf_score": 0.032, "similarity": 0.99}]

    def assemble(self, seeds, budget):
        return SimpleNamespace(hits=[SearchHit(HIT.doc_id, HIT.chunk_id,
                                               HIT.source_type, HIT.title,
                                               HIT.content, HIT.distance)])

    def close(self):
        self.closed = True


class FakeAnswerModel:
    def __init__(self, answer=f"It measures latency. [{DOC_ID}]", metadata=META):
        self.text = answer
        self.last_generation = metadata

    def answer(self, question, hits):
        if question == "incomplete":
            partial = GenerationMetadata("resp_incomplete", "incomplete", "max_output_tokens",
                                         110, 10, 2048, 0, 2158, 1.0)
            self.last_generation = partial
            raise AnswerGenerationStatusError(partial, "unfinished citation [dsid_")
        return self.text


class FakeAgent:
    limits = SimpleNamespace(max_context_tokens=6000)

    def run(self, question, strategy):
        assert strategy == "hybrid"
        return {"answer": f"Agent answer [{DOC_ID}]", "status": "complete",
                "citation_validity": "valid", "cited_ids": [DOC_ID],
                "context_hits": [vars(HIT)], "model_calls": [{"input_tokens": 5,
                "output_tokens": 3, "total_tokens": 8}], "tool_calls": 2,
                "termination_reason": "evidence_verified"}


class FakeAdaptive:
    def run(self, question):
        return {"answer": "No source supports the requested identifier.",
                "answer_status": "insufficient_evidence", "citation_validity": "not_applicable",
                "cited_ids": [], "context_hits": [], "model_calls": [],
                "tool_calls": 1, "termination_reason": "insufficient_evidence"}


@pytest.fixture
def engine():
    tools = FakeTools()
    return RAGEngine(tools, FakeAnswerModel(), FakeAgent(), FakeAdaptive(), APISettings())


def test_engine_modes_and_generation_failure(engine):
    hybrid = engine.chat("purpose", "hybrid")
    assert hybrid["answer_status"] == "sufficient"
    assert hybrid["citations"][0]["document_id"] == DOC_ID
    assert hybrid["token_usage"]["cached_input_tokens"] == 20
    assert hybrid["retrieval_calls"] == hybrid["llm_calls"] == 1
    assert engine.chat("purpose", "agentic")["retrieval_calls"] == 2
    assert engine.chat("unknown", "adaptive")["answer_status"] == "insufficient_evidence"
    incomplete = engine.chat("incomplete", "hybrid")
    assert incomplete["answer"] == ""
    assert incomplete["answer_status"] == "error"
    assert incomplete["termination_reason"] == "response_incomplete:max_output_tokens"
    assert incomplete["token_usage"]["output_tokens"] == 2048


def test_engine_invalid_citation_and_no_evidence(engine):
    engine.answer_model.text = "Unsupported [dsid_unknown]"
    invalid = engine.chat("purpose", "hybrid")
    assert invalid["answer_status"] == "partial"
    assert invalid["citations"] == []
    assert invalid["termination_reason"] == "invalid_citation"
    missing = engine.chat("missing", "hybrid")
    assert missing["answer_status"] == "insufficient_evidence"
    assert missing["llm_calls"] == 0


def test_settings_validation_and_usage():
    assert APISettings.from_env({}).default_mode == "hybrid"
    with pytest.raises(ValueError):
        APISettings.from_env({"RAG_API_CHUNK_DATABASE": "bad;DROP TABLE x"})
    with pytest.raises(ValueError):
        APISettings.from_env({"RAG_API_DEFAULT_MODE": "vector"})
    assert _usage([{"input_tokens": 2}, {"input_tokens": 3,
                                             "cached_input_tokens": 1}])["input_tokens"] == 5


def test_api_contract_and_provider_mocked_integration(engine):
    app = create_app(APISettings(), lambda settings: engine)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {"status": "ready", "indexed_chunks": 12}
        modes = client.get("/api/v1/modes").json()
        assert modes["default_mode"] == "hybrid"
        assert {item["name"] for item in modes["modes"]} == {"hybrid", "agentic", "adaptive"}
        search = client.post("/api/v1/search", json={"query": "purpose"})
        assert search.status_code == 200
        assert search.json()["results"][0]["score_type"] == "rrf"
        assert search.json()["results"][0]["document_id"] == DOC_ID
        chat = client.post("/api/v1/chat", json={"question": "purpose"})
        assert chat.status_code == 200
        payload = chat.json()
        assert payload["execution_mode"] == "hybrid"
        assert payload["request_id"] == chat.headers["X-Request-ID"]
        assert payload["answer_status"] == "sufficient"
        assert payload["citations"][0]["document_id"] == DOC_ID
        assert payload["token_usage"]["total_tokens"] == 130
        assert client.post("/api/v1/chat", json={"question": "purpose", "mode": "agentic"}).json()["execution_mode"] == "agentic"
        assert client.post("/api/v1/chat", json={"question": "unknown", "mode": "adaptive"}).json()["answer_status"] == "insufficient_evidence"
        assert client.get(f"/api/v1/documents/{DOC_ID}").json()["content"] == "Full source"
        absent = client.get("/api/v1/documents/dsid_absent")
        assert absent.status_code == 404
        assert absent.json()["request_id"] == absent.headers["X-Request-ID"]
        assert client.post("/api/v1/chat", json={"question": " "}).status_code == 422
        assert client.post("/api/v1/chat", json={"question": "purpose", "mode": "unknown"}).status_code == 422
    assert engine.tools.closed


def test_openapi_documents_every_route(engine):
    app = create_app(APISettings(), lambda settings: engine)
    schema = app.openapi()
    assert set(schema["paths"]) >= {"/health", "/ready", "/api/v1/modes",
                                    "/api/v1/search", "/api/v1/chat",
                                    "/api/v1/documents/{document_id}"}
    chat = schema["paths"]["/api/v1/chat"]["post"]
    assert chat["requestBody"]["content"]["application/json"]["schema"]
    assert chat["responses"]["200"]["content"]["application/json"]["schema"]


def test_api_timeout_and_central_error_handling(engine):
    settings = APISettings(request_timeout_seconds=0.01)
    app = create_app(settings, lambda _: engine)
    original = engine.chat
    with TestClient(app) as client:
        engine.chat = lambda *args: (time.sleep(0.05), {})[1]
        timeout = client.post("/api/v1/chat", json={"question": "purpose"})
        assert timeout.status_code == 504
        assert timeout.json()["error"] == "request_timeout"
    app = create_app(APISettings(), lambda _: engine)
    with TestClient(app, raise_server_exceptions=False) as client:
        engine.chat = lambda *args: (_ for _ in ()).throw(RuntimeError("provider secret"))
        failure = client.post("/api/v1/chat", json={"question": "purpose"})
        assert failure.status_code == 503
        assert "provider secret" not in failure.text
        engine.chat = original
