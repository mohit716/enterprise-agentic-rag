"""EAR-9 local FastAPI boundary. No ingestion or retrieval defaults are changed."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import re
from time import perf_counter
from typing import Callable
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .api_engine import APISettings, RAGEngine, build_engine
from .api_models import (ChatRequest, ChatResponse, DocumentResponse, ErrorResponse,
                         HealthResponse, ModeInfo, ModesResponse, ReadyResponse,
                         SearchRequest, SearchResponse)


logger = logging.getLogger("enterprise_rag.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False


def _log(event: str, **fields) -> None:
    logger.info(json.dumps({"event": event, **fields}, separators=(",", ":")))


def get_engine(request: Request) -> RAGEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine is not ready")
    return engine


def create_app(settings: APISettings | None = None,
               engine_factory: Callable[[APISettings], RAGEngine] = build_engine) -> FastAPI:
    settings = settings or APISettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = await asyncio.to_thread(engine_factory, settings)
        app.state.engine = engine
        try:
            yield
        finally:
            app.state.engine = None
            await asyncio.to_thread(engine.close)

    app = FastAPI(
        title="Enterprise RAG API", version="1.0.0",
        description=("Local EAR-9 API over the existing 212-document chunk index. "
                     "Hybrid is the recommended mode; agentic and adaptive are opt-in. "
                     "The service is local-only and has no authentication yet."),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = None

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = str(uuid4())
        request.state.request_id = request_id
        started = perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        _log("http_request", request_id=request_id, method=request.method,
             path=request.url.path, status_code=response.status_code,
             latency_seconds=round(perf_counter() - started, 6))
        return response

    def error(request: Request, status: int, code: str, message: str) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid4()))
        _log("http_error", request_id=request_id, error=code, status_code=status)
        return JSONResponse(status_code=status,
                            content=ErrorResponse(request_id=request_id, error=code,
                                                  message=message).model_dump())

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return error(request, exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return error(request, 422, "validation_error", "Invalid request body or parameters")

    @app.exception_handler(asyncio.TimeoutError)
    async def timeout_error(request: Request, exc: asyncio.TimeoutError):
        return error(request, 504, "request_timeout", "The RAG request exceeded its time limit")

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        _log("unhandled_exception",
             request_id=getattr(request.state, "request_id", "unknown"),
             type=type(exc).__name__)
        return error(request, 503, "provider_unavailable", "RAG dependency failed")

    async def bounded(function, *args):
        # Python cannot kill a blocked provider thread. Provider and agent call
        # limits remain active; this bound controls the HTTP wait only.
        return await asyncio.wait_for(asyncio.to_thread(function, *args),
                                      timeout=settings.request_timeout_seconds)

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    async def health():
        return HealthResponse()

    @app.get("/ready", response_model=ReadyResponse,
             responses={503: {"model": ErrorResponse}}, tags=["operations"])
    async def ready(engine: RAGEngine = Depends(get_engine)):
        try:
            count = await bounded(engine.ready)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail="RAG index or storage is unavailable") from exc
        return ReadyResponse(indexed_chunks=count)

    @app.get("/api/v1/modes", response_model=ModesResponse, tags=["rag"])
    async def modes():
        return ModesResponse(default_mode=settings.default_mode, modes=[
            ModeInfo(name="hybrid", recommended=True,
                     description="Conventional hybrid retrieval and balanced context; lowest measured cost."),
            ModeInfo(name="agentic", recommended=False,
                     description="Bounded LangGraph analysis, retrieval, evidence check, and verification."),
            ModeInfo(name="adaptive", recommended=False,
                     description="Evidence-driven hybrid fast path with bounded agent escalation."),
        ])

    @app.post("/api/v1/search", response_model=SearchResponse,
              responses={422: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
              tags=["rag"])
    async def search(body: SearchRequest, request: Request,
                     engine: RAGEngine = Depends(get_engine)):
        if not body.query.strip():
            raise HTTPException(status_code=422, detail="Query must not be blank")
        result = await bounded(engine.search, body.query.strip(), body.strategy)
        return SearchResponse(request_id=request.state.request_id, **result)

    @app.post("/api/v1/chat", response_model=ChatResponse,
              responses={422: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
              tags=["rag"])
    async def chat(body: ChatRequest, request: Request,
                   engine: RAGEngine = Depends(get_engine)):
        if not body.question.strip():
            raise HTTPException(status_code=422, detail="Question must not be blank")
        result = await bounded(engine.chat, body.question.strip(), body.mode or settings.default_mode)
        return ChatResponse(request_id=request.state.request_id, **result)

    @app.get("/api/v1/documents/{document_id}", response_model=DocumentResponse,
             responses={404: {"model": ErrorResponse}}, tags=["rag"])
    async def document(document_id: str, engine: RAGEngine = Depends(get_engine)):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", document_id):
            raise HTTPException(status_code=422, detail="Invalid document ID")
        value = await bounded(engine.document, document_id)
        if value is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return DocumentResponse(document_id=value.doc_id, title=value.title,
                                source_type=value.source_type, content=value.content)

    return app


app = create_app()


def main() -> None:
    import uvicorn

    host = os.environ.get("RAG_API_HOST", "127.0.0.1")
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("EAR-9 has no authentication; bind the API to loopback")
    uvicorn.run("enterprise_rag.api:app", host=host,
                port=int(os.environ.get("RAG_API_PORT", "8000")))
