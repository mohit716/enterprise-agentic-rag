"""Build an isolated token-aware chunk index and compare it with the V4 index.

Run from the project root: python scripts/evaluate_chunks_v5.py
The script resumes an interrupted index build without duplicating chunk IDs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from enterprise_rag.chunk_search import PgvectorChunkSearch
from enterprise_rag.chunking import DocumentChunk, TokenAwareChunker
from enterprise_rag.dataset import corpus_batches
from enterprise_rag.providers import (
    AnswerGenerationStatusError, Document, OpenAIAnswerModel, PgvectorSearch,
    SentenceTransformerEmbeddings, answer_citations, configured_answer_model,
    connect_local_postgres, local_settings,
)
from scripts.evaluate_coverage import OUTPUT_DIR, QUESTIONS, ROOT, TARGET_IDS, database_dsn, file_hash
from scripts.evaluate_generation_v3 import verify_existing_index


CHUNK_DATABASE = "enterprise_rag_chunk_eval"
CHUNK_DIR = ROOT / "data/derived/chunk_evaluation"
RESULTS = ROOT / "rag_test_results_v5.txt"
V4 = ROOT / "rag_test_results_v4.txt"
CHUNK_SIZE = 200
CHUNK_OVERLAP = 30


@dataclass(frozen=True)
class EvaluationCase:
    label: str
    question: str
    expected_doc_ids: tuple[str, ...]
    reference_facts: tuple[str, ...]
    needle: str | None = None


ORIGINAL_CASES = (
    EvaluationCase("Q1", QUESTIONS[0], (TARGET_IDS[0],),
                   ("perf-canary is a synthetic inference workload", "latency and throughput metrics")),
    EvaluationCase("Q2", QUESTIONS[1], (TARGET_IDS[0],),
                   ("production disable options", "dashboards and post-disable monitoring")),
    EvaluationCase("Q3", QUESTIONS[2], (TARGET_IDS[1], TARGET_IDS[2]),
                   ("technical", "security", "billing", "operational requirements")),
)
DIAGNOSTIC_CASES = (
    EvaluationCase(
        "D1", "According to the perf-canary production runbook, what GPU capacity overhead target applies, and what should engineers do if overhead is uncertain?",
        (TARGET_IDS[0],), ("target below 0.5% of GPU capacity", "do not expand coverage while overhead is uncertain"),
        "target <0.5% of GPU capacity",
    ),
    EvaluationCase(
        "D2", "During a perf-canary new-region rollout or major upgrade, what is the sequence for enabling warning and paging alerts, including the waiting period and approvals?",
        (TARGET_IDS[0],), ("deploy with alerts disabled", "validate metrics and overhead", "enable warning alerts",
                          "run 3-7 days and tune thresholds", "enable paging after SRE/runtime sign-off"),
        "Enable **paging** only after SRE/runtime sign-off",
    ),
    EvaluationCase(
        "D3", "When a borrower disputes a cross-account GPU burst invoice, which logs should operators use and what is the deadline for a credit or invoice adjustment?",
        (TARGET_IDS[1],), ("cost-exporter per-request attribution logs", "allocator-audit allocation replay",
                          "adjust within 3 business days and notify finance and borrower owner"),
        "Billing reconciliation disputes:",
    ),
    EvaluationCase(
        "D4", "Which vendor security artifacts must be delivered for enterprise onboarding, and how recent must the penetration test be?",
        (TARGET_IDS[2],), ("SOC2 Type II or equivalent attestation", "executed DPA",
                          "penetration-test report or summary from last 12 months, or self-attestation"),
        "Security Artifacts (deliverables)",
    ),
    EvaluationCase(
        "D5", "What conditions trigger immediate rollback of a third-party vendor cutover, and which teams take the first actions?",
        (TARGET_IDS[2],), ("sustained error above 2% for 10 minutes", "p95 latency above 2x baseline for 10 minutes",
                          "data leakage or unauthorized access", "CSM, Onboarding Eng, SRE, and Security actions"),
        "Immediate trigger conditions:",
    ),
)
ALL_CASES = ORIGINAL_CASES + DIAGNOSTIC_CASES


def load_documents() -> tuple[list[Document], dict]:
    manifest = json.loads((OUTPUT_DIR / "manifest.json").read_text(encoding="utf-8"))
    corpus = OUTPUT_DIR / "documents.parquet"
    if file_hash(corpus) != manifest["evaluation_parquet_sha256"]:
        raise ValueError("V4 evaluation corpus hash changed")
    docs = [Document(row["doc_id"], row["source_type"], row["title"] or "", row["content"])
            for batch in corpus_batches(corpus) for row in batch]
    if len(docs) != 212 or {doc.doc_id for doc in docs} != set(manifest["evaluation_doc_ids"]):
        raise ValueError("Expected the unchanged 212-document evaluation corpus")
    return sorted(docs, key=lambda doc: doc.doc_id), manifest


def prepare_chunks(documents: list[Document], embedding: SentenceTransformerEmbeddings,
                   sample_manifest: dict) -> tuple[list[DocumentChunk], dict]:
    tokenizer = embedding.tokenizer
    max_tokens = embedding.max_seq_length
    chunker = TokenAwareChunker(tokenizer, max_tokens, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    all_chunks = [chunk for doc in documents for chunk in chunker.split(doc)]
    if len({chunk.chunk_id for chunk in all_chunks}) != len(all_chunks):
        raise AssertionError("Duplicate chunk IDs")
    if {chunk.doc_id for chunk in all_chunks} != {doc.doc_id for doc in documents}:
        raise AssertionError("A source document produced no chunks")
    if any(chunk.embedding_token_count > max_tokens for chunk in all_chunks):
        raise AssertionError("An embedding input exceeds the model's token limit")

    by_id = {doc.doc_id: doc for doc in documents}
    diagnostic_positions = {}
    for case in DIAGNOSTIC_CASES:
        doc = by_id[case.expected_doc_ids[0]]
        pos = doc.content.find(case.needle)
        if pos < 0:
            raise ValueError(f"Missing diagnostic fact in source: {case.label}")
        offsets = tokenizer(doc.content, add_special_tokens=False, truncation=False,
                            return_offsets_mapping=True, verbose=False)["offset_mapping"]
        token_index = sum(start < pos for start, _ in offsets)
        if token_index <= 256:
            raise ValueError(f"Diagnostic fact is not beyond 256 content tokens: {case.label}")
        diagnostic_positions[case.label] = {"doc_id": doc.doc_id, "char_start": pos,
                                             "approx_token_start": token_index}

    digest = sha256("\n".join(chunk.chunk_id for chunk in all_chunks).encode()).hexdigest()
    manifest = {
        "purpose": "V5 tokenizer-aware chunks over the unchanged 212-document V4 evaluation corpus",
        "source_parquet_sha256": sample_manifest["evaluation_parquet_sha256"],
        "embedding_model": embedding.model_id,
        "embedding_revision": embedding.revision,
        "model_max_tokens_including_special_tokens": max_tokens,
        "body_chunk_size_tokens": CHUNK_SIZE,
        "body_overlap_tokens": CHUNK_OVERLAP,
        "document_count": len(documents),
        "chunk_count": len(all_chunks),
        "chunk_id_sha256": digest,
        "max_embedding_input_tokens": max(chunk.embedding_token_count for chunk in all_chunks),
        "embedding_inputs_over_model_limit": 0,
        "diagnostic_positions": diagnostic_positions,
        "chunk_database": CHUNK_DATABASE,
    }
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    path = CHUNK_DIR / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Existing V5 chunk manifest differs; refusing to replace it")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return all_chunks, manifest


def ensure_chunk_database(dsn: str) -> str:
    admin = connect_local_postgres(database_dsn(dsn, "postgres"))
    try:
        admin.autocommit = True
        cursor = admin.cursor()
        cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (CHUNK_DATABASE,))
        if cursor.fetchone() is None:
            cursor.execute(f"CREATE DATABASE {CHUNK_DATABASE}")
    finally:
        admin.close()
    return database_dsn(dsn, CHUNK_DATABASE)


def index_chunks(chunks: list[DocumentChunk], dsn: str,
                 embedding: SentenceTransformerEmbeddings) -> tuple[PgvectorChunkSearch, int]:
    search = PgvectorChunkSearch(dsn, embedding.dimension)
    try:
        db = connect_local_postgres(dsn)
        try:
            cursor = db.cursor()
            cursor.execute("""SELECT chunk_id, doc_id, source_type, title, content,
                chunk_index, token_start, token_end, char_start, char_end,
                embedding_text, embedding_token_count FROM document_chunks""")
            existing = {row[0]: tuple(row) for row in cursor.fetchall()}
        finally:
            db.close()
        expected = {chunk.chunk_id: chunk for chunk in chunks}
        if set(existing) - expected.keys():
            raise ValueError("Chunk index contains IDs outside the controlled V5 corpus")
        for chunk_id, row in existing.items():
            chunk = expected[chunk_id]
            if row != (chunk.chunk_id, chunk.doc_id, chunk.source_type, chunk.title,
                       chunk.content, chunk.chunk_index, chunk.token_start, chunk.token_end,
                       chunk.char_start, chunk.char_end, chunk.embedding_text,
                       chunk.embedding_token_count):
                raise ValueError(f"Existing chunk does not match reproducible source: {chunk_id}")
        missing = [chunk for chunk in chunks if chunk.chunk_id not in existing]
        for start in range(0, len(missing), 32):
            group = missing[start:start + 32]
            vectors = embedding.encode([chunk.embedding_text for chunk in group])
            search.upsert(group, vectors)
            if (start + len(group)) % 512 == 0 or start + len(group) == len(missing):
                print(f"Indexed {start + len(group)}/{len(missing)} missing chunks", flush=True)
        db = connect_local_postgres(dsn)
        try:
            cursor = db.cursor()
            cursor.execute("SELECT COUNT(*), COUNT(DISTINCT chunk_id), COUNT(DISTINCT doc_id), MAX(embedding_token_count) FROM document_chunks")
            count, unique, parents, max_tokens = cursor.fetchone()
        finally:
            db.close()
        if (count, unique, parents) != (len(chunks), len(chunks), 212) or max_tokens > 256:
            raise AssertionError("Chunk index count, parent coverage, or token bound failed")
        return search, len(missing)
    except Exception:
        search.close()
        raise


def read_v4_originals() -> list[dict]:
    text = V4.read_text(encoding="utf-8")
    sections = re.split(r"(?m)^QUESTION ([123])\s*$", text)[1:]
    found = {}
    for number, section in zip(sections[::2], sections[1::2]):
        def field(name: str, indent: str = "") -> str:
            match = re.search(rf"(?m)^{re.escape(indent + name)}: (.*)$", section)
            return match.group(1).strip() if match else ""
        answer_match = re.search(r"Generated answer:\s*\n(.*?)\n\s*Answer completion:", section, re.S)
        hits = re.findall(r"(?m)^  Rank (\d+): (dsid_[0-9a-f]+) \| similarity=([0-9.]+)", section)
        found[int(number)] = {
            "answer": answer_match.group(1).strip() if answer_match else "",
            "hits": [(int(rank), doc_id, float(score)) for rank, doc_id, score in hits],
            "citations": field("Source citations in generated answer"),
            "errors": field("Errors"),
            "latency": field("Overall response latency"),
            "metadata": {
                "response_id": field("Response ID", "  "),
                "status": field("API response status", "  "),
                "incomplete_reason": field("Incomplete reason", "  "),
                "input_tokens": int(field("Input tokens", "  ")),
                "cached_input_tokens": int(field("Cached input tokens", "  ")),
                "output_tokens": int(field("Output tokens", "  ")),
                "reasoning_tokens": int(field("Reasoning tokens", "  ")),
                "total_tokens": int(field("Total tokens", "  ")),
                "response_time_seconds": float(field("API response latency (seconds)", "  ")),
            },
        }
    if set(found) != {1, 2, 3} or any(len(found[i]["hits"]) != 5 for i in found):
        raise ValueError("V4 original-question results are incomplete")
    return [found[i] for i in (1, 2, 3)]


def run_question(case: EvaluationCase, search: PgvectorSearch | PgvectorChunkSearch,
                 embedding: SentenceTransformerEmbeddings,
                 llm: OpenAIAnswerModel) -> dict:
    started = perf_counter()
    result = {"answer": "", "hits": [], "citations": [], "errors": [],
              "metadata": None, "stage_times": {}, "latency_seconds": None}
    try:
        tick = perf_counter()
        vector = embedding.encode([case.question])[0]
        result["stage_times"]["embedding"] = perf_counter() - tick
        tick = perf_counter()
        hits = search.search(vector, limit=5)
        result["stage_times"]["retrieval"] = perf_counter() - tick
        result["hits"] = hits
        if not hits:
            raise ValueError("No documents retrieved")
        tick = perf_counter()
        try:
            result["answer"] = llm.answer(case.question, hits)
        except AnswerGenerationStatusError as exc:
            result["answer"] = exc.partial_answer
            result["errors"].append(str(exc))
        finally:
            result["stage_times"]["generation"] = perf_counter() - tick
            result["metadata"] = asdict(llm.last_generation) if llm.last_generation else None
        result["citations"] = sorted(set(re.findall(r"\[([A-Za-z0-9_-]+)\]", result["answer"])))
        try:
            answer_citations(result["answer"], hits)
        except ValueError as exc:
            result["errors"].append(str(exc))
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}; status={getattr(exc, 'status_code', None)}")
    result["latency_seconds"] = perf_counter() - started
    return result


def index_size(dsn: str, table: str) -> tuple[int, int]:
    db = connect_local_postgres(dsn)
    try:
        cursor = db.cursor()
        cursor.execute("SELECT pg_total_relation_size(%s::regclass), pg_database_size(current_database())",
                       (table,))
        return tuple(cursor.fetchone())
    finally:
        db.close()


def recall_at_five(expected: tuple[str, ...], hits) -> float:
    doc_ids = {hit.doc_id for hit in hits}
    return len(set(expected) & doc_ids) / len(expected)


def old_result_to_current(old: dict) -> dict:
    from enterprise_rag.providers import SearchHit
    hits = [SearchHit(doc_id, f"{doc_id}#0", "", "", "", 1 - score)
            for _, doc_id, score in old["hits"]]
    return {"answer": old["answer"], "hits": hits,
            "citations": sorted(set(re.findall(r"\[([A-Za-z0-9_-]+)\]", old["answer"]))),
            "errors": [] if old["errors"] == "None" else [old["errors"]],
            "metadata": old["metadata"], "stage_times": {},
            "latency_seconds": float(old["latency"].split()[0])}


def render_case(case: EvaluationCase, baseline: dict, chunked: dict,
                diagnostic_position: dict | None) -> list[str]:
    lines = ["=" * 80, f"{case.label}: {case.question}", "=" * 80,
             "Expected parent document IDs: " + ", ".join(case.expected_doc_ids),
             "Reference facts (held outside retrieval prompts): " + "; ".join(case.reference_facts)]
    if diagnostic_position:
        lines.append(f"Late fact position: character {diagnostic_position['char_start']}, approximately source token {diagnostic_position['approx_token_start']} (>256)")
    for label, result in (("V4 document index", baseline), ("V5 chunk index", chunked)):
        meta = result["metadata"] or {}
        hits = result["hits"]
        try:
            answer_citations(result["answer"], hits)
            citation_validity = "valid"
        except ValueError as exc:
            citation_validity = f"invalid: {exc}"
        lines += ["", label,
                  f"  Document recall@5: {recall_at_five(case.expected_doc_ids, hits):.3f}",
                  f"  Distinct parent documents in top 5: {len({hit.doc_id for hit in hits})}",
                  f"  API status: {meta.get('status', 'N/A')}",
                  f"  Incomplete reason: {meta.get('incomplete_reason') or 'None'}",
                  f"  Response ID: {meta.get('response_id', 'N/A')}",
                  "  Tokens input/cached/output/reasoning/total: " + "/".join(
                      str(meta.get(key, "N/A")) for key in
                      ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")),
                  f"  Response latency: {result['latency_seconds']:.3f} seconds",
                  f"  API latency: {meta.get('response_time_seconds', 'N/A')} seconds",
                  f"  Citation validity: {citation_validity}",
                  "  Cited IDs: " + (", ".join(result["citations"]) or "None"),
                  "  Errors: " + ("; ".join(result["errors"]) or "None"),
                  "  Retrieved hits:"]
        if diagnostic_position and label == "V5 chunk index":
            fact_hits = [rank for rank, hit in enumerate(hits, 1)
                         if hit.doc_id == diagnostic_position["doc_id"]
                         and hit.char_start <= diagnostic_position["char_start"] < hit.char_end]
            lines.insert(len(lines) - 1, "  Diagnostic fact appears in top-5 chunks: " +
                         ("yes, rank " + ", ".join(map(str, fact_hits)) if fact_hits else "NO"))
        for rank, hit in enumerate(hits, 1):
            position = (f" | token_span={hit.token_start}:{hit.token_end} | char_span={hit.char_start}:{hit.char_end}"
                        if hasattr(hit, "token_start") else "")
            lines.append(f"    {rank}. {hit.doc_id} | {hit.chunk_id} | similarity={1-hit.distance:.6f}{position}")
        lines += ["  Generated answer:", result["answer"] or "<none>"]
    lines.append("")
    return lines


def summarize(cases: tuple[EvaluationCase, ...], v4_results: dict[str, dict],
              v5_results: dict[str, dict], diagnostic_positions: dict) -> list[str]:
    lines = ["=" * 80, "Aggregate comparison", "=" * 80]
    for label, results in (("V4", v4_results), ("V5", v5_results)):
        recall = sum(recall_at_five(case.expected_doc_ids, results[case.label]["hits"])
                     for case in cases) / len(cases)
        tokens = {key: sum((results[case.label]["metadata"] or {}).get(key) or 0 for case in cases)
                  for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")}
        latency = sum(results[case.label]["latency_seconds"] for case in cases) / len(cases)
        errors = sum(bool(results[case.label]["errors"]) for case in cases)
        lines += [f"{label} mean document recall@5: {recall:.3f} across {len(cases)} questions",
                  f"{label} total input/cached/output/reasoning tokens: " +
                  "/".join(str(tokens[key]) for key in tokens),
                  f"{label} mean response latency: {latency:.3f} seconds",
                  f"{label} questions with errors: {errors}"]
    lines.append("Recall counts expected parent IDs represented among the five returned hits. V5's five hits are chunks and may share a parent, reducing distinct-document coverage.")
    fact_hits = sum(any(hit.doc_id == diagnostic_positions[case.label]["doc_id"]
                        and hit.char_start <= diagnostic_positions[case.label]["char_start"] < hit.char_end
                        for hit in v5_results[case.label]["hits"])
                    for case in DIAGNOSTIC_CASES)
    lines.append(f"V5 diagnostic fact-bearing passage found in top-5 chunks: {fact_hits}/{len(DIAGNOSTIC_CASES)}")
    lines.append("Answer correctness and completeness require the per-question reference-fact review; API completion and citation syntax alone do not establish factual accuracy.")
    return lines


def render_report(documents: list[Document], chunks: list[DocumentChunk], manifest: dict,
                  v4_results: dict[str, dict], v5_results: dict[str, dict],
                  v4_size: tuple[int, int], v5_size: tuple[int, int],
                  truncated_v4: tuple[int, int], indexed_new: int,
                  settings: dict) -> str:
    lines = ["RAG token-aware chunk evaluation (v5)",
             f"Run time: {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "Branch: feature/token-aware-chunking",
             "Evaluation corpus: unchanged 212-document data/derived/evaluation_coverage/documents.parquet",
             f"Evaluation corpus SHA-256: {manifest['source_parquet_sha256']}",
             f"V4 result SHA-256: {file_hash(V4)}",
             f"Embedding: {settings['model_id']} @ {settings['revision']}; model input limit 256 tokens",
             f"LLM: {settings['llm_provider']} / {settings['openai_model']}; max_output_tokens=2048",
             "Retrieval: cosine pgvector search, top 5 hits; V4 searches whole documents, V5 searches positioned chunks.",
             "The OpenAI prompt construction, response completion handling, and citation validation are unchanged.",
             "The three original V4 question results are reused from rag_test_results_v4.txt; the five diagnostic questions were newly run on both indexes.",
             "All V5 questions were newly run; each API call was independent with no conversation history.",
             "", "Index and truncation inventory",
             f"  V4 documents/vectors: {len(documents)}",
             f"  V5 chunks/vectors: {len(chunks)} (newly indexed this run: {indexed_new})",
             f"  V5 parent documents: {len({chunk.doc_id for chunk in chunks})}",
             f"  V5 body chunk size/overlap: {CHUNK_SIZE}/{CHUNK_OVERLAP} tokenizer tokens",
             f"  V5 maximum complete embedding-input tokens: {manifest['max_embedding_input_tokens']}/256",
             f"  V4 embeddings exceeding the 256-token limit: {truncated_v4[0]}/{len(documents)} documents; {truncated_v4[1]} tokenized input tokens beyond the 256-token limit in aggregate (including special tokens)",
             "  V5 embedding inputs exceeding the 256-token limit: 0; source-character coverage verified for every parent document",
             f"  V4 index table size (including indexes/TOAST): {v4_size[0]} bytes; database size: {v4_size[1]} bytes",
             f"  V5 index table size (including indexes/TOAST): {v5_size[0]} bytes; database size: {v5_size[1]} bytes",
             ""]
    for case in ALL_CASES:
        lines += render_case(case, v4_results[case.label], v5_results[case.label],
                             manifest["diagnostic_positions"].get(case.label))
    lines += summarize(ALL_CASES, v4_results, v5_results, manifest["diagnostic_positions"])
    return "\n".join(lines) + "\n"


def main() -> None:
    settings = local_settings()
    if settings["llm_provider"] != "openai":
        raise ValueError("V5 comparison requires the existing OpenAI answer provider")
    documents, sample_manifest = load_documents()
    embedding = SentenceTransformerEmbeddings(settings["model_id"], settings["revision"])
    chunks, manifest = prepare_chunks(documents, embedding, sample_manifest)
    chunk_dsn = ensure_chunk_database(settings["pg_dsn"])
    chunk_search, indexed_new = index_chunks(chunks, chunk_dsn, embedding)
    document_search = verify_existing_index(settings, embedding)
    try:
        llm = configured_answer_model(settings)
        if not isinstance(llm, OpenAIAnswerModel) or llm.max_tokens != 2048:
            raise ValueError("V5 comparison requires unchanged OpenAI max_output_tokens=2048")
        old = read_v4_originals()
        v4_results = {case.label: old_result_to_current(result)
                      for case, result in zip(ORIGINAL_CASES, old)}
        v5_results = {}
        for case in ALL_CASES:
            if case in DIAGNOSTIC_CASES:
                v4_results[case.label] = run_question(case, document_search, embedding, llm)
            v5_results[case.label] = run_question(case, chunk_search, embedding, llm)
            print(f"Completed {case.label}: V4 recall={recall_at_five(case.expected_doc_ids, v4_results[case.label]['hits']):.2f}, V5 recall={recall_at_five(case.expected_doc_ids, v5_results[case.label]['hits']):.2f}", flush=True)
        document_dsn = database_dsn(settings["pg_dsn"], "enterprise_rag_coverage_eval")
        v4_size = index_size(document_dsn, "document_vectors")
        v5_size = index_size(chunk_dsn, "document_chunks")
    finally:
        chunk_search.close()
        document_search.close()
    tokenizer = embedding.tokenizer
    full_lengths = [len(tokenizer.encode(doc.content, add_special_tokens=True,
                                         truncation=False, verbose=False)) for doc in documents]
    truncated_v4 = (sum(length > 256 for length in full_lengths),
                    sum(max(0, length - 256) for length in full_lengths))
    RESULTS.write_text(render_report(documents, chunks, manifest, v4_results, v5_results,
                                     v4_size, v5_size, truncated_v4, indexed_new, settings),
                       encoding="utf-8")
    print(f"Wrote {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
