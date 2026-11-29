"""Thin service adapter over the frozen EAR-7 RAG implementations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import re
from threading import Lock
from time import perf_counter
from urllib.parse import urlsplit, urlunsplit

from .agentic import (BalancedRetrievalTools, BoundedAgenticRAG,
                      configured_agent_limits)
from .api_models import ExecutionMode, SearchStrategy
from .evidence_driven import EvidenceDrivenRAG
from .providers import (AnswerGenerationStatusError, AzuriteBlobStorage,
                        EVIDENCE_COMPLETE_INSTRUCTIONS, OpenAIAnswerModel,
                        SentenceTransformerEmbeddings, answer_citations,
                        local_settings)


@dataclass(frozen=True)
class APISettings:
    default_mode: ExecutionMode = "hybrid"
    request_timeout_seconds: float = 100.0
    openai_timeout_seconds: float = 60.0
    chunk_database: str = "enterprise_rag_chunk_eval"
    blob_container: str = "documents-eval"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "APISettings":
        if env is None:
            from dotenv import load_dotenv
            load_dotenv()
        values = os.environ if env is None else env
        settings = cls(
            default_mode=values.get("RAG_API_DEFAULT_MODE", "hybrid"),
            request_timeout_seconds=float(values.get("RAG_API_REQUEST_TIMEOUT_SECONDS", "100")),
            openai_timeout_seconds=float(values.get("RAG_API_OPENAI_TIMEOUT_SECONDS", "60")),
            chunk_database=values.get("RAG_API_CHUNK_DATABASE", "enterprise_rag_chunk_eval"),
            blob_container=values.get("RAG_API_BLOB_CONTAINER", "documents-eval"),
        )
        if settings.default_mode not in {"hybrid", "agentic", "adaptive"}:
            raise ValueError("RAG_API_DEFAULT_MODE must be hybrid, agentic, or adaptive")
        if settings.request_timeout_seconds < 1 or settings.openai_timeout_seconds < 1:
            raise ValueError("API timeouts must be positive")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", settings.chunk_database):
            raise ValueError("Invalid RAG_API_CHUNK_DATABASE")
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,62}", settings.blob_container):
            raise ValueError("Invalid RAG_API_BLOB_CONTAINER")
        return settings


def _database_dsn(dsn: str, database: str) -> str:
    parts = urlsplit(dsn)
    return urlunsplit((parts.scheme, parts.netloc, f"/{database}", parts.query, parts.fragment))


def _usage(calls: list[dict]) -> dict[str, int]:
    fields = ("input_tokens", "cached_input_tokens", "output_tokens",
              "reasoning_tokens", "total_tokens")
    return {field: sum(int(call.get(field) or 0) for call in calls) for field in fields}


def _citations(cited_ids: list[str], context_hits: list[dict]) -> list[dict]:
    by_document: dict[str, dict] = {}
    for hit in context_hits:
        doc_id = hit["doc_id"]
        item = by_document.setdefault(doc_id, {
            "document_id": doc_id, "title": hit["title"],
            "source_type": hit["source_type"], "chunk_ids": [],
        })
        if hit["chunk_id"] not in item["chunk_ids"]:
            item["chunk_ids"].append(hit["chunk_id"])
    return [by_document[doc_id] for doc_id in cited_ids if doc_id in by_document]


class RAGEngine:
    """Serializes shared pg8000 connections and per-call generation metadata."""

    def __init__(self, tools: BalancedRetrievalTools, answer_model: OpenAIAnswerModel,
                 agent: BoundedAgenticRAG, adaptive: EvidenceDrivenRAG,
                 settings: APISettings):
        self.tools, self.answer_model = tools, answer_model
        self.agent, self.adaptive, self.settings = agent, adaptive, settings
        self._lock = Lock()

    def close(self) -> None:
        self.tools.close()

    def ready(self) -> int:
        with self._lock:
            cursor = self.tools.db.cursor()
            cursor.execute("SELECT COUNT(*) FROM document_chunks")
            count = int(cursor.fetchone()[0])
            if count < 1 or not self.tools.storage._container.exists():
                raise RuntimeError("Evaluation chunk index or document storage is unavailable")
            return count

    def search(self, query: str, strategy: SearchStrategy) -> dict:
        started = perf_counter()
        with self._lock:
            hits, trace = self.tools.search(query, strategy)
        scores = {row["chunk_id"]: row for row in trace}
        results = []
        for rank, hit in enumerate(hits, 1):
            row = scores.get(hit.chunk_id, {})
            score = (row.get("rrf_score") if strategy == "hybrid"
                     else row.get("similarity"))
            results.append({
                "document_id": hit.doc_id, "chunk_id": hit.chunk_id,
                "title": hit.title, "source_type": hit.source_type,
                "rank": rank, "score": float(score if score is not None else 1 - hit.distance),
                "score_type": "rrf" if strategy == "hybrid" else "cosine_similarity",
                "snippet": hit.content[:500], "chunk_index": hit.chunk_index,
            })
        return {"strategy": strategy, "results": results,
                "latency_seconds": perf_counter() - started, "retrieval_calls": 1}

    def document(self, document_id: str):
        with self._lock:
            return self.tools.storage.get(document_id)

    def chat(self, question: str, mode: ExecutionMode) -> dict:
        started = perf_counter()
        with self._lock:
            if mode == "hybrid":
                row = self._conventional_hybrid(question)
            elif mode == "agentic":
                row = self.agent.run(question, "hybrid")
            elif mode == "adaptive":
                row = self.adaptive.run(question)
            else:
                raise ValueError(f"Unknown execution mode: {mode}")
        raw_status = row.get("answer_status") or row.get("status", "error")
        status = {"complete": "sufficient", "insufficient": "insufficient_evidence",
                  "failed": "error"}.get(raw_status, raw_status)
        if status not in {"sufficient", "partial", "insufficient_evidence", "error"}:
            status = "error"
        validity = row.get("citation_validity", "not_checked")
        if validity.startswith("invalid") and status == "sufficient":
            status = "partial"
        answer = row.get("answer", "")
        if status == "error":
            answer = ""  # A failed or incomplete model response is never a successful answer.
        calls = [call for call in row.get("model_calls", []) if call]
        cited_ids = row.get("cited_ids", []) if validity == "valid" else []
        return {
            "answer": answer, "execution_mode": mode, "answer_status": status,
            "citations": _citations(cited_ids, row.get("context_hits", [])),
            "latency_seconds": perf_counter() - started,
            "token_usage": _usage(calls),
            "retrieval_calls": int(row.get("tool_calls", 0)),
            "llm_calls": len(calls),
            "termination_reason": row.get("termination_reason", "unknown"),
            "errors": row.get("errors", []),
        }

    def _conventional_hybrid(self, question: str) -> dict:
        seeds, _ = self.tools.search(question, "hybrid")
        if not seeds:
            return {"answer": "I could not find evidence in the indexed documents to answer this question.",
                    "answer_status": "insufficient_evidence", "cited_ids": [],
                    "citation_validity": "not_applicable", "model_calls": [],
                    "tool_calls": 1, "context_hits": [], "termination_reason": "no_retrieved_evidence"}
        selection = self.tools.assemble(seeds, self.agent.limits.max_context_tokens)
        hits = selection.hits
        context_hits = [asdict(hit) for hit in hits]
        try:
            answer = self.answer_model.answer(question, hits)
        except AnswerGenerationStatusError as exc:
            return {"answer": "", "answer_status": "error", "cited_ids": [],
                    "citation_validity": "not_checked",
                    "model_calls": [asdict(exc.metadata)], "tool_calls": 1,
                    "context_hits": context_hits,
                    "termination_reason": f"response_{exc.metadata.status}:{exc.metadata.incomplete_reason}",
                    "errors": [str(exc)]}
        metadata = ([asdict(self.answer_model.last_generation)]
                    if self.answer_model.last_generation else [])
        try:
            cited = answer_citations(answer, hits)
        except ValueError as exc:
            return {"answer": answer, "answer_status": "partial", "cited_ids": [],
                    "citation_validity": f"invalid: {exc}", "model_calls": metadata,
                    "tool_calls": 1, "context_hits": context_hits,
                    "termination_reason": "invalid_citation", "errors": [str(exc)]}
        if not cited:
            return {"answer": answer,
                    "answer_status": ("insufficient_evidence" if _is_abstention(answer) else "partial"),
                    "cited_ids": [], "citation_validity": "valid", "model_calls": metadata,
                    "tool_calls": 1, "context_hits": context_hits,
                    "termination_reason": "no_cited_evidence", "errors": []}
        return {"answer": answer, "answer_status": "sufficient",
                "cited_ids": cited, "citation_validity": "valid",
                "model_calls": metadata, "tool_calls": 1,
                "context_hits": context_hits, "termination_reason": "completed",
                "errors": []}


def _is_abstention(answer: str) -> bool:
    return bool(re.search(r"\b(cannot|could not|can't|do not|don't|insufficient|no)\b"
                          r".{0,90}\b(evidence|information|source|document|answer)\b",
                          answer, re.IGNORECASE | re.DOTALL))


def build_engine(settings: APISettings) -> RAGEngine:
    """Build only from local providers and the existing 212-document chunk index."""
    from openai import OpenAI

    local = local_settings()
    if local["llm_provider"] != "openai":
        raise ValueError("The EAR-9 agentic and adaptive API modes require LLM_PROVIDER=openai")
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is required")
    embedding = SentenceTransformerEmbeddings(local["model_id"], local["revision"])
    storage = AzuriteBlobStorage(local["azurite"], container=settings.blob_container)
    tools = BalancedRetrievalTools(
        _database_dsn(local["pg_dsn"], settings.chunk_database), embedding, storage,
        max_chars_per_hit=int(os.environ.get("OPENAI_CONTEXT_CHARS_PER_HIT", "12000")),
    )
    try:
        client = OpenAI(timeout=settings.openai_timeout_seconds, max_retries=0)
        limits = configured_agent_limits()
        answer_model = OpenAIAnswerModel(
            local["openai_model"], timeout=int(settings.openai_timeout_seconds),
            max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "2048")),
            max_chars_per_hit=int(os.environ.get("OPENAI_CONTEXT_CHARS_PER_HIT", "12000")),
            client=client, instructions=EVIDENCE_COMPLETE_INSTRUCTIONS,
        )
        agent = BoundedAgenticRAG(tools, client, local["openai_model"], limits)
        adaptive = EvidenceDrivenRAG(tools, answer_model, client,
                                     local["openai_model"], limits, fast_path="hybrid")
        return RAGEngine(tools, answer_model, agent, adaptive, settings)
    except Exception:
        tools.close()
        raise
