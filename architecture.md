# Current local architecture

The versioned EAR-7 evaluation reports and implementations are preserved. The application decision is [ADR 0001](docs/adr/0001-application-rag-mode.md).

The EAR-9 FastAPI process loads the existing pinned Sentence Transformers embedding model, 212-document chunk index in local PostgreSQL/pgvector, and source documents in Azurite. `/api/v1/search` exposes top-five chunk retrieval. `/api/v1/chat` uses conventional hybrid retrieval and balanced6000 context by default; V11 LangGraph agentic and V13 evidence-driven adaptive modes are explicit alternatives. The OpenAI Responses adapter validates completion status and document citations. Request and response schemas are in `src/enterprise_rag/api_models.py`; the service adapter is in `api_engine.py`; HTTP handling is in `api.py`.

The API is bound to loopback because authentication belongs to EAR-11. Startup requires a populated local chunk index and configured OpenAI key. Readiness checks the chunk table and Azurite container. Runtime does not ingest, mutate the index, load benchmark labels, or use reference answers.
