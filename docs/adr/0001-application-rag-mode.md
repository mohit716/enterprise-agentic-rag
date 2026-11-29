# ADR 0001: Use conventional hybrid RAG as the application default

Status: accepted for the EAR-9 local API, 2026-11-28. This decision does not rewrite the V1–V13 experiments or their saved defaults.

## Decision

The application API defaults to conventional hybrid retrieval: top-five PostgreSQL full-text plus pgvector chunk retrieval fused with RRF, V8 balanced6000 context assembly, the V10 evidence-completeness answer prompt, and the existing completion and citation validators. `RAG_API_DEFAULT_MODE` can select another mode locally. `agentic` exposes the bounded V11 LangGraph path; `adaptive` exposes V13 evidence-driven hybrid fast path with bounded escalation. The `/api/v1/chat` request can select any of these modes explicitly.

## Evidence

The [V13 report](../../rag_test_results_v13.txt) contains fresh matched measurements on an untouched ten-question set (eight source-backed, two corpus-absent). Each cell was run once; correctness and completeness were manually reviewed against frozen sources. Cost estimates exclude local embedding, storage, infrastructure, taxes, and cache-write premiums.

| Mode | Correct | Complete | Document/evidence recall | Safe abstentions | Valid citations | Mean latency | Observed cached cost | Normalized uncached cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V10 vector | 10/10 | 10/10 | 1.00 / 15/15 | 2/2 | 10/10 | 2.643 s | $0.00510 | $0.00510 |
| Conventional hybrid | 10/10 | 10/10 | 1.00 / 15/15 | 2/2 | 10/10 | 2.656 s | $0.00518 | $0.00570 |
| V11 full agentic | 10/10 | 8/10 | 1.00 / 15/15 | 2/2 | 10/10 | 6.379 s | $0.01720 | $0.01817 |
| V12 deterministic adaptive | 10/10 | 10/10 | 1.00 / 15/15 | 2/2 | 10/10 | 2.488 s | $0.00281 | $0.00597 |
| V13 evidence-driven adaptive | 10/10 | 10/10 | 1.00 / 15/15 | 2/2 | 10/10 | 4.291 s | $0.01222 | $0.01324 |

The development E7 regression is decisive for the retrieval choice: V10 vector omitted the required Orchid Tech source, while hybrid ranked it fourth and answered without an agent. V13 used the same evidence but its extra assessment did not add retrieval coverage. On the holdout, conventional hybrid matched the best observed answer quality with much lower cost and latency than full agentic. V13 saved 28.9% observed cached cost and 27.2% normalized uncached cost against V11, below its 40% target.

## Limits and consequences

This is a local, reduced 212-document corpus. Ten holdout questions and one run per cell cannot establish general production quality or latency variance. The hybrid score is RRF, not a calibrated similarity. V11 can make several retrieval and LLM calls, increase cost and latency, and still label supported answers partial. V13 can escalate unnecessarily (J7), incur repeated evidence checks, and was slower and costlier than conventional hybrid in this set. Both remain selectable for cases that benefit from their explicit assessment or iterative retrieval, within their existing call, token, and time limits. The API does not automatically route traffic to them.

No frontend, authentication, Azure migration, or retrieval optimization is part of this decision. Revisit the default after a larger, representative evaluation with repeated trials and production constraints.
