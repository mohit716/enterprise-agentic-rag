"""Versioned HTTP contracts for the local RAG service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


ExecutionMode = Literal["hybrid", "agentic", "adaptive"]
AnswerStatus = Literal["sufficient", "partial", "insufficient_evidence", "error"]
SearchStrategy = Literal["hybrid", "vector"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready"] = "ready"
    indexed_chunks: int


class ModeInfo(BaseModel):
    name: ExecutionMode
    description: str
    recommended: bool


class ModesResponse(BaseModel):
    default_mode: ExecutionMode
    modes: list[ModeInfo]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000, examples=["What does perf-canary measure?"])
    strategy: SearchStrategy = "hybrid"


class SearchResult(BaseModel):
    document_id: str
    chunk_id: str
    title: str
    source_type: str
    rank: int
    score: float
    score_type: Literal["rrf", "cosine_similarity"]
    snippet: str
    chunk_index: int


class SearchResponse(BaseModel):
    request_id: str
    strategy: SearchStrategy
    results: list[SearchResult]
    latency_seconds: float
    retrieval_calls: int


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000, examples=["What is the purpose of perf-canary?"])
    mode: ExecutionMode | None = None


class Citation(BaseModel):
    document_id: str
    title: str
    source_type: str
    chunk_ids: list[str]


class TokenUsage(BaseModel):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    execution_mode: ExecutionMode
    answer_status: AnswerStatus
    citations: list[Citation]
    latency_seconds: float
    token_usage: TokenUsage
    retrieval_calls: int
    llm_calls: int
    termination_reason: str
    errors: list[str] = Field(default_factory=list)


class DocumentResponse(BaseModel):
    document_id: str
    title: str
    source_type: str
    content: str


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    message: str
