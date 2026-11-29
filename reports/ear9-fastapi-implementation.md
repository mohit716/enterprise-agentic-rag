# EAR-9 FastAPI implementation report

## Jira review and scope

[EAR-9](https://mohitsharmamsh8.atlassian.net/browse/EAR-9) calls for a stable FastAPI boundary with grounded answer and citation payloads, bounded errors, local baseline integration, and agentic integration. It depends on EAR-5 and integrates EAR-7; it enables the later UI and authentication work. The epic has no child issues or detailed endpoint contract. Its cited root `architecture.md` did not exist before this work, so this branch adds one and records the application default in [ADR 0001](../docs/adr/0001-application-rag-mode.md). The user requested six specific endpoints, Pydantic contracts, DI, timeouts, logging, and tests; these extend the epic's high-level deliverables without conflicting with them. Authentication is deferred to EAR-11, so this API binds to loopback only.

## Implemented boundary

- `GET /health`: process liveness.
- `GET /ready`: populated chunk index and Azurite container availability.
- `GET /api/v1/modes`: available chat modes and configured default.
- `POST /api/v1/search`: top-five hybrid or vector chunk hits with rank, score type, source metadata, and short snippets. Hybrid scores are RRF values; vector scores are cosine similarity.
- `POST /api/v1/chat`: hybrid, agentic, or adaptive answer with structured status, validated citations, request ID, token totals, retrieval and LLM call counts, latency, termination reason, and errors.
- `GET /api/v1/documents/{document_id}`: original Azurite document.

OpenAPI is generated at `/openapi.json`; interactive documentation is at `/docs`. The API reuses V8/V10/V11/V13 components and the existing isolated chunk index. The application default is conventional hybrid. It does not change any experimental configuration or report. External providers are constructed once at startup and can be replaced through the engine factory or FastAPI dependency override for tests. Shared pg8000 connections and last-generation metadata are guarded by a service lock. Errors use a consistent request-ID envelope and do not expose provider messages. Structured JSON logs include request ID, route, status, and latency, not question text, document content, or credentials.

API wait time is configurable with `RAG_API_REQUEST_TIMEOUT_SECONDS`; OpenAI client timeout is `RAG_API_OPENAI_TIMEOUT_SECONDS`. Existing agent call, iteration, output, context, and execution limits remain configurable through the `RAG_AGENT_*` variables. Python cannot terminate a provider thread that has already entered a blocking call; a timed-out HTTP request stops waiting while the provider's own timeout and agent bounds still apply. Agent errors and incomplete generation yield structured `error` or `partial` answers, never an unmarked successful answer. Conventional no-evidence responses abstain, and unsupported citation IDs are rejected.

## Verification

The API suite mocks retrieval, storage, generation, and agent providers. It covers modes, schema, citations, incomplete model responses, absent evidence, invalid IDs, missing documents, readiness, timeout, and centralized errors.

- `python -m pytest -q`: **66 passed, 1 skipped**. The skipped test is the pre-existing opt-in local integration test.
- Local FastAPI startup against healthy Docker services: `GET /health` **200**; `GET /ready` **200**, with **2,532 indexed chunks**.
- Local read-only API smoke: hybrid `POST /api/v1/search` **200**, five hits, with the requested perf-canary runbook ranked first; `GET /api/v1/documents/dsid_e54ef48bae78474684a957cf613d47d5` **200** with the expected runbook title.
- No live OpenAI call was made by the EAR-9 tests or smoke checks. Provider-mocked chat integration verified the HTTP contract and mode dispatch. End-to-end live answer quality remains represented by the preserved V10–V13 evaluation reports, not a new EAR-9 benchmark.
