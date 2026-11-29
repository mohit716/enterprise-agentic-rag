# Enterprise Agentic RAG: local experiments and API

This repository contains a working, local-first retrieval and answer-generation
pipeline evaluated on a bounded sample of EnterpriseRAG-Bench. V1–V13 reports
preserve the incremental experiments. The EAR-9 API recommends conventional
hybrid RAG; bounded agentic and evidence-driven adaptive modes remain selectable.
The V4 whole-document baseline has a 2,048-token OpenAI output limit and strict citation checks.
Downloaded Parquet and derived samples stay outside Git. Runtime retrieval reads
only document fields and never loads benchmark answers, answer facts, or
expected IDs. The repository includes regression tests and sanitized evaluation
reports; it does not claim full-corpus or production search quality.

## Architecture and implemented capabilities

`src/enterprise_rag/dataset.py` audits the pinned benchmark snapshot and builds
a deterministic, question-label-free development sample. `cli.py` provides the
audit, sampling, and smoke commands. `providers.py` defines the document,
embedding, Blob storage, vector search, and answer contracts. The local path is:

```text
Pinned EnterpriseRAG-Bench Parquet -> document-only sample
  -> Sentence Transformers (all-MiniLM-L6-v2, pinned revision, 384 dimensions)
  -> Azurite Blob storage + PostgreSQL/pgvector (one vector per document)
  -> cosine-distance top-five retrieval -> OpenAI Responses API
  -> answer with validated retrieved-document citations
```

The OpenAI request uses `store=False`, a bounded context per hit, a timeout,
and an output-token limit. The adapter records response status, token usage,
latency, and incomplete-response details. Ollama is an explicit local alternative
for answers. There is no automatic provider fallback, document chunking,
production Azure Search adapter, or end-to-end held-out benchmark score yet.

## Dataset audit and sample

Install Python 3.12 or newer. Create a virtual environment, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[test]"
.\.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('onyx-dot-app/EnterpriseRAG-Bench', repo_type='dataset', revision='69916e31c68aa5963c00248fd7f0bc12d04fd235', allow_patterns=['data/documents/test.parquet','data/questions/test.parquet'], local_dir='data/raw')"
.\.venv\Scripts\python -m enterprise_rag.cli audit
.\.venv\Scripts\python -m enterprise_rag.cli sample
.\.venv\Scripts\python -m pytest -q
```

The download command fetches about 1.41 GB. `audit` writes a full-scan JSON
report in `reports/dataset-audit.json`. The checked-in summary is
[reports/dataset-audit.md](reports/dataset-audit.md). `sample` writes 209
document rows and ten question-only development prompts under
`data/derived/sample/`, plus a manifest with the seed, hashes, source counts,
and coverage. It selects per-source short, medium, and long documents using
measured p50/p95 content lengths; documents needed by selected development
questions are added. The remaining 490 questions stay held out. This sample is
for integration work, not a replacement for full-corpus retrieval evaluation.
The observed local integration results are in
[reports/local-smoke.md](reports/local-smoke.md).

## Local services and OpenAI answers

Install Docker Engine with Compose. For a fresh setup, copy `.env.example` to
`.env`, replace the PostgreSQL password placeholder in both
`POSTGRES_PASSWORD` and `PG_DSN`, and set `OPENAI_API_KEY`. The host PostgreSQL
port is 55432 by default; change `POSTGRES_PORT` and the port in `PG_DSN`
together if needed. Keep `.env` local;
it is ignored by Git. Azurite and PostgreSQL bind only to loopback and persist
data in Docker volumes. OpenAI is the configured answer provider. Its default
model is `gpt-6-luna`, and each call has a timeout and output token limit.
`OPENAI_CONTEXT_CHARS_PER_HIT` bounds how much of each retrieved document is
sent to the model; its default is 12,000 characters.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m enterprise_rag.cli llm-smoke
docker compose up -d
docker compose ps
python -m enterprise_rag.cli infra-smoke
python -m enterprise_rag.cli embedding-smoke
python -m enterprise_rag.cli rag-smoke --question "What are the multipart upload limits?"
docker compose down
```

`llm-smoke` makes one small OpenAI API request using a synthetic document and
checks its answer and citation. It does not need Docker or benchmark data.
`infra-smoke` checks an Azurite Blob write/read and missing record, PostgreSQL
connectivity, and the pgvector extension. `embedding-smoke` records the pinned
Sentence Transformers model, revision, output dimensions, and a real two-item
batch. `rag-smoke` indexes the bounded local sample, retrieves documents from
pgvector, and asks OpenAI for a cited answer. The sample's document IDs remain
the citation IDs. This initial slice embeds each entire document as one unit;
the model may truncate long content, so retrieval quality is not a benchmark
result. Chunking belongs to EAR-4. Pass an unanswerable question to inspect
that path manually; the prompt instructs the model to admit missing evidence.

To repeat the controlled coverage evaluation, run `python scripts/evaluate_coverage.py`
from the project root while Compose is healthy and `.env` contains the local
PostgreSQL and OpenAI settings. This writes a separate 212-document corpus and
manifest in `data/derived/evaluation_coverage/` by preserving all 209 original
development documents and adding three specified raw documents. It uses the
local PostgreSQL database `enterprise_rag_coverage_eval` and Azurite container
`documents-eval`, verifies document IDs and contents in both, and writes
`rag_test_results_v2.txt` with three independent questions and a comparison
against the redacted baseline `rag_test_results.txt`. Existing records are checked before indexing,
so rerunning it does not add duplicate vectors. It makes three OpenAI calls.

To rerun the same three questions after changing answer-generation handling,
run `python scripts/evaluate_generation_v3.py`. It verifies the existing
212-document evaluation index without ingesting records and writes
`rag_test_results_v3.txt` with response status, token usage, citations, and
comparisons with V1 and V2. That run used a 1,024-token output limit, and its
Question 3 response was incomplete. The current default is 2,048 tokens. Run
`python scripts/evaluate_generation_v4.py` for the current limit; it writes
`rag_test_results_v4.txt` with API usage and comparisons against V1 through
V3. Incomplete API responses are reported with their termination reason and
partial text. The versioned reports preserve questions, answers, retrieval
ranks, citations, timings, and API status. The V1 baseline omits all 15 full
retrieved document bodies while retaining the fields consumed by the evaluation
scripts. Historical SHA-256 references in the V2–V4 reports refer to the original
V1 file before that redaction.

## Recorded evaluation results

- The full dataset audit scanned 511,962 documents and 500 questions. The
  deterministic development sample has 209 documents and ten question-only
  prompts; 490 questions remain held out.
- A separate 212-document coverage evaluation added three specified supporting
  documents. Its three-question V4 run used the existing isolated index, with
  no new ingestion. All three API responses completed and all three generated
  answers passed citation validation. The third answer included cited technical,
  security, billing, and operational sections.
- V3's third response had been incomplete at the 1,024-token limit. V4 used
  2,048 tokens and completed. These are three targeted checks, not an aggregate
  RAG benchmark score. See [V4 results](rag_test_results_v4.txt) and the
  [local integration report](reports/local-smoke.md).

To use Ollama instead, set `LLM_PROVIDER=ollama` in `.env`, install Ollama, and
run `ollama pull llama3.2:3b`. There is no automatic fallback between models.

## Token-aware chunk experiment

Run `python scripts/evaluate_chunks_v5.py` to compare the V4 document index
with a separate V5 index in the local `enterprise_rag_chunk_eval` database.
The V5 chunker uses the pinned embedding model's tokenizer, defaults to 200
body tokens with 30 tokens of overlap, prefixes the full document title to
each embedding input, and checks that the complete input stays within the
model's 256-token limit. It retains exact source substrings, parent document
IDs, source types, chunk IDs, and token/character positions. The derived
manifest is in `data/derived/chunk_evaluation/manifest.json`. Repeated runs
verify existing chunks and only embed missing IDs.

The fixed eight-question comparison is in [V5 results](rag_test_results_v5.txt).
In this run, both indexes retrieved all expected parent documents within five
hits, but V5 often missed the specific passage needed to answer. Its input
token use fell, while strict answer completeness fell from 8/8 to 3/8 on the
targeted questions. The chunk index is an experiment on this feature branch;
the V4 index and results remain the basic RAG baseline.

V6 tested larger chunk retrieval limits; V7 tested neighboring chunks and
parent documents; V8 added balanced multi-document context assembly. Their
saved comparisons are [V6](rag_test_results_v6.txt),
[V7](rag_test_results_v7.txt), and [V8](rag_test_results_v8.txt).

## Hybrid retrieval experiment

Run `python scripts/evaluate_hybrid_v9.py` to reproduce the [V9 report](rag_test_results_v9.txt)
from its saved checkpoint. V9 uses PostgreSQL full-text search over chunk
titles and content alongside the existing pgvector search, then combines the
top 20 candidates from each with equal-weight reciprocal rank fusion. All
chunk strategies use V8 balanced context assembly with a 6000-token proxy
budget. The evaluation compares V4, V8, lexical-only, and hybrid on the
original eight questions and eight frozen, previously unused questions over
the same 212-document corpus. Source anchors and expected document IDs are
used only for evaluation after generation. The held-out definition is in
`scripts/heldout_v9.py`; its checkpoint and manual review are under
`data/derived/hybrid_evaluation_v9/`.

`PgvectorHybridSearch` in `src/enterprise_rag/hybrid_search.py` accepts
`vector`, `lexical`, and `hybrid` strategies. For an opt-in chunk-search
instance, `configured_chunk_search()` reads `RAG_CHUNK_RETRIEVAL_STRATEGY`,
`RAG_CHUNK_CANDIDATE_LIMIT`, and `RAG_RRF_K`. The application default remains
the existing whole-document vector search. PostgreSQL full-text ranking is
not Azure BM25 or semantic ranking.

## Answer-generation reliability experiment

Run `python scripts/evaluate_generation_v10.py` to recreate the
[V10 report](rag_test_results_v10.txt) from its local checkpoint. The script
uses the saved V9 contexts for V8 vector and V9 hybrid retrieval, so each
original/revised prompt pair receives identical ordered evidence. The revised
prompt is available as `EVIDENCE_COMPLETE_INSTRUCTIONS` in
`src/enterprise_rag/providers.py` and is opt-in through the
`OpenAIAnswerModel` constructor. The default instructions remain the original
ones. The citation validator ignores Go slice and Markdown syntax while still
rejecting malformed and unknown document IDs. Quality review and generation
metadata are stored under `data/derived/generation_evaluation_v10/`.

## Bounded agentic retrieval experiment

Run `python scripts/evaluate_agentic_v11.py` to recreate the
[V11 report](rag_test_results_v11.txt) from its local checkpoint. The V11
LangGraph workflow analyzes the question, retrieves through the existing
vector or hybrid chunk tools, assembles V8 balanced context, checks evidence,
and can try at most two further retrieval rounds. It then generates and
verifies an answer, validates short source aliases, and maps citations back to
original document IDs. The eight new evaluation questions are frozen in
`scripts/heldout_v11.py`; checkpoints and manual review are under
`data/derived/agentic_evaluation_v11/`.

`BoundedAgenticRAG` and `AgentLimits` are in
`src/enterprise_rag/agentic.py`. `configured_agent_limits()` reads the
`RAG_AGENT_MAX_ADDITIONAL_ITERATIONS`, `RAG_AGENT_MAX_LLM_CALLS`,
`RAG_AGENT_MAX_TOOL_CALLS`, `RAG_AGENT_MAX_CONTEXT_TOKENS`,
`RAG_AGENT_MAX_OUTPUT_TOKENS`, `RAG_AGENT_MAX_TOTAL_OUTPUT_TOKENS`,
`RAG_AGENT_MAX_EXECUTION_SECONDS`, and `RAG_AGENT_MAX_SUBQUERIES` environment
variables for an opt-in instance. The evaluation uses the recorded defaults.
The application default remains the original document-vector pipeline.

## Adaptive agentic retrieval experiment

`AdaptiveRAG` in `src/enterprise_rag/adaptive.py` is opt-in. It routes direct
questions to the V10 vector/revised-prompt path and multi-part or ambiguous
questions to a separate V12 LangGraph agent. A completed conventional answer
that explicitly says required evidence was not found escalates to the agent.
The agent distinguishes required gaps from optional context, carries exact
technical terms into follow-up queries, and suppresses equivalent searches.
The original V10/V11 implementations and application default are unchanged.

The frozen development and evaluation questions are in `scripts/v12_sets.py`.
To reproduce the [V12 report](rag_test_results_v12.txt) from its checkpoint,
run `python scripts/evaluate_adaptive_v12.py render`. For a new experiment,
run the same script with `dev`, inspect and grade the development results,
then run `freeze` before `eval`. The evaluation command rejects changed
routing code, question split, model, limits, corpus, or prior reports. The
checkpoint, frozen configuration, and manual review are stored under
`data/derived/adaptive_evaluation_v12/`. Fresh evaluation calls incur OpenAI
API charges. The existing 24 V11 questions informed development but were not
reused as an untouched V12 test set.

## Evidence-driven adaptive retrieval experiment

`EvidenceDrivenRAG` in `src/enterprise_rag/evidence_driven.py` is opt-in. It
starts with vector or hybrid top-five chunk retrieval and V8 balanced context.
A structured evidence check identifies requested parts supported by that
context. Sufficient evidence goes to the existing revised-prompt answer model
with short source aliases. Missing required evidence enters a bounded
LangGraph agent seeded with the first retrieval batch, so it does not repeat
the initial search. The agent can return a supported partial answer or an
explicit insufficient-evidence response. The V10, V11, and V12 paths remain
available separately.

Run `python scripts/evaluate_evidence_v13.py render` to recreate the
[V13 report](rag_test_results_v13.txt) from its checkpoint. The experiment
ran `dev`, then `freeze`, then `eval`; the evaluation command rejects changes
to the frozen corpus, questions, models, limits, implementation, and prior
reports. The source-backed holdout and corpus-absent probes are defined in
`scripts/v13_sets.py`. Checkpoint, frozen configuration, and manual review
are under `data/derived/evidence_evaluation_v13/`. Fresh evaluation calls
incur OpenAI API charges. V13 is not the application default.

## EAR-9 local FastAPI service

See [ADR 0001](docs/adr/0001-application-rag-mode.md) for the measured mode
decision and [the implementation report](reports/ear9-fastapi-implementation.md)
for Jira scope, limitations, and tests. The API reads the existing populated
`enterprise_rag_chunk_eval` PostgreSQL database and `documents-eval` Azurite
container from the isolated 212-document evaluation. Run the V5 ingestion
script first if those stores are empty. Set `OPENAI_API_KEY` only in the ignored
`.env` file. Install dependencies and start the local services:

```powershell
python -m pip install -e ".[test]"
docker compose up -d
ear-api
```

The API binds to `127.0.0.1:8000` by default. Open
`http://127.0.0.1:8000/docs` for interactive OpenAPI documentation, or fetch
`http://127.0.0.1:8000/openapi.json`. It has no authentication yet and rejects
non-loopback binding. `/health` checks process liveness; `/ready` requires the
populated chunk index and Azurite. The existing CLI's whole-document default
and V1–V13 experiment configurations are unchanged.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
Invoke-RestMethod http://127.0.0.1:8000/api/v1/modes
Invoke-RestMethod http://127.0.0.1:8000/api/v1/search -Method Post -ContentType 'application/json' -Body '{"query":"What does perf-canary measure?","strategy":"hybrid"}'
Invoke-RestMethod http://127.0.0.1:8000/api/v1/chat -Method Post -ContentType 'application/json' -Body '{"question":"What does perf-canary measure?","mode":"hybrid"}'
Invoke-RestMethod http://127.0.0.1:8000/api/v1/chat -Method Post -ContentType 'application/json' -Body '{"question":"What does perf-canary measure?","mode":"agentic"}'
Invoke-RestMethod http://127.0.0.1:8000/api/v1/chat -Method Post -ContentType 'application/json' -Body '{"question":"What does perf-canary measure?","mode":"adaptive"}'
Invoke-RestMethod http://127.0.0.1:8000/api/v1/documents/dsid_e54ef48bae78474684a957cf613d47d5
```

The chat response contains `answer`, `execution_mode`, `answer_status`
(`sufficient`, `partial`, `insufficient_evidence`, or `error`), `citations`,
`request_id`, `latency_seconds`, `token_usage`, `retrieval_calls`, `llm_calls`,
`termination_reason`, and `errors`. Set `RAG_API_DEFAULT_MODE`,
`RAG_API_REQUEST_TIMEOUT_SECONDS`, `RAG_API_OPENAI_TIMEOUT_SECONDS`,
`RAG_API_CHUNK_DATABASE`, or `RAG_API_BLOB_CONTAINER` in `.env` if needed.
The existing `RAG_AGENT_*` bounds and `LLM_MAX_TOKENS` still apply.

To clear local database and Blob data, run `docker compose down -v` after
stopping the services. This deletes both Docker volumes. Raw Parquet and the
sample under `data/` are separate files and are not changed by that command.

For the opt-in live storage and search contract test, set
`$env:RUN_LOCAL_INTEGRATION='1'` and run
`python -m pytest tests/test_local_integration.py -q` while Compose is up.
Remove the environment variable afterward.

## Contracts and boundaries

- `Document`, `SearchHit`, and the storage, embedding, search, and answer
  protocols are in `src/enterprise_rag/providers.py`. Local adapters use
  Azurite, PostgreSQL + pgvector, the pinned `all-MiniLM-L6-v2` revision,
  and OpenAI by default. Provider selection is explicit; there is no Azure or
  Ollama fallback.
- `corpus_batches()` rejects Parquet containing any benchmark question/label
  column. The sampled document Parquet contains only `doc_id`, `source_type`,
  `title`, and `content`. Gold answers remain in ignored raw question data.
- The local storage, PostgreSQL, and Ollama adapters reject non-loopback
  endpoints. The OpenAI adapter uses the official Responses API with
  `store=False`. Cloud search integration and ranking parity require separate
  tests.
- Default unit tests make no paid network calls. `llm-smoke` and `rag-smoke`
  make explicit OpenAI requests. No Azure account is required.
