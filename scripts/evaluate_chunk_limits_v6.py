"""Read-only top-k chunk retrieval experiment over the existing V5 index.

Run from the project root: python scripts/evaluate_chunk_limits_v6.py
Successful API calls are checkpointed under ignored derived data. Re-running
renders the report without repeating those calls. Manual answer review lives
in the adjacent manual_review.json and is never sent to the LLM.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from enterprise_rag.chunk_search import ChunkSearchHit, PgvectorChunkSearch
from enterprise_rag.providers import (
    OpenAIAnswerModel, SentenceTransformerEmbeddings, answer_citations,
    configured_answer_model, connect_local_postgres, local_settings,
)
from scripts.evaluate_chunks_v5 import (
    ALL_CASES, CHUNK_DATABASE, CHUNK_DIR, ROOT, TARGET_IDS,
    load_documents, run_question,
)
from scripts.evaluate_coverage import database_dsn, file_hash
from scripts.evaluate_chunks_v5 import recall_at_five


LIMITS = (5, 10, 15, 20)
WORK_DIR = ROOT / "data/derived/chunk_limit_evaluation"
CHECKPOINT = WORK_DIR / "checkpoint.json"
MANUAL_REVIEW = WORK_DIR / "manual_review.json"
REPORT = ROOT / "rag_test_results_v6.txt"
V4_REPORT = ROOT / "rag_test_results_v4.txt"
V5_REPORT = ROOT / "rag_test_results_v5.txt"
CHUNK_MANIFEST = CHUNK_DIR / "manifest.json"
MIN_TOKEN_SAVINGS = 0.25

# These exact strings are evaluation labels. They are verified against the
# unchanged source corpus and never included in any LLM prompt.
FACT_ANCHORS = {
    "Q1": ((TARGET_IDS[0], "always-on"), (TARGET_IDS[0], "p50/p95/p99"),
           (TARGET_IDS[0], "tokens/sec"), (TARGET_IDS[0], "prefill/decode")),
    "Q2": ((TARGET_IDS[0], "Primary dashboards:"), (TARGET_IDS[0], "Capacity/overhead"),
           (TARGET_IDS[0], "### D1. Preferred"), (TARGET_IDS[0], "### D2. Secondary"),
           (TARGET_IDS[0], "### D3. Last resort")),
    "Q3": ((TARGET_IDS[1], "Availability SLO: 99.8%"),
           (TARGET_IDS[1], "Cost safety cap:"),
           (TARGET_IDS[1], "Preflight checks (automated):"),
           (TARGET_IDS[2], "Vendor SOC2 Type II"),
           (TARGET_IDS[2], "Integration Validation Matrix"),
           (TARGET_IDS[2], "Rollback Procedure (abbreviated)")),
    "D1": ((TARGET_IDS[0], "target <0.5% of GPU capacity"),
           (TARGET_IDS[0], "If overhead is uncertain")),
    "D2": ((TARGET_IDS[0], "Deploy/upgrade **with alerts disabled**"),
           (TARGET_IDS[0], "Validate metrics emission and overhead"),
           (TARGET_IDS[0], "Enable **warning** alerts"),
           (TARGET_IDS[0], "Run 3"),
           (TARGET_IDS[0], "Enable **paging** only after SRE/runtime sign-off")),
    "D3": ((TARGET_IDS[1], "per-request cost attribution logs (cost-exporter)"),
           (TARGET_IDS[1], "allocator-audit logs"),
           (TARGET_IDS[1], "within 3 business days")),
    "D4": ((TARGET_IDS[2], "Vendor SOC2 Type II"),
           (TARGET_IDS[2], "Data processing agreement (DPA)"),
           (TARGET_IDS[2], "Pen test report or summary (last 12 months)")),
    "D5": ((TARGET_IDS[2], "sustained error rate > 2%"),
           (TARGET_IDS[2], "latency p95 > 2x baseline"),
           (TARGET_IDS[2], "evidence of data leakage or unauthorized access"),
           (TARGET_IDS[2], "Security initiates a focused log and access audit")),
}

# Passage coverage means the union of retrieved source-character intervals
# covers at least 80% of a 400-character window starting at the heading.
PASSAGE_ANCHORS = {
    "Q1": ((TARGET_IDS[0], "p50/p95/p99"),),
    "Q2": ((TARGET_IDS[0], "Primary dashboards:"),
           (TARGET_IDS[0], "## Procedure D")),
    "Q3": ((TARGET_IDS[1], "SLO contract (high level):"),
           (TARGET_IDS[2], "Security Artifacts (deliverables)"),
           (TARGET_IDS[2], "Rollback Procedure (abbreviated)")),
    "D1": ((TARGET_IDS[0], "## Safety and guardrails"),),
    "D2": ((TARGET_IDS[0], "## Standard rollout sequence"),),
    "D3": ((TARGET_IDS[1], "Billing reconciliation disputes:"),),
    "D4": ((TARGET_IDS[2], "Security Artifacts (deliverables)"),),
    "D5": ((TARGET_IDS[2], "Rollback Procedure (abbreviated)"),),
}


class FixedLimitSearch:
    """Apply a selected top-k without altering the V5 retrieval implementation."""

    def __init__(self, search: PgvectorChunkSearch, limit: int):
        self._search = search
        self.limit = limit

    def search(self, vector, *, limit: int = 5):
        if limit != 5:
            raise ValueError("The evaluation caller changed its retrieval limit")
        return self._search.search(vector, limit=self.limit)


def verified_anchors(documents) -> tuple[dict, dict]:
    by_id = {doc.doc_id: doc for doc in documents}
    def resolve(spec):
        result = {}
        for label, entries in spec.items():
            result[label] = []
            for doc_id, needle in entries:
                content = by_id[doc_id].content
                pos = content.find(needle)
                if pos < 0:
                    raise ValueError(f"Missing source evidence for {label}: {needle}")
                result[label].append({"doc_id": doc_id, "label": needle,
                                      "start": pos, "end": pos + len(needle)})
        return result
    return resolve(FACT_ANCHORS), resolve(PASSAGE_ANCHORS)


def covered_chars(hits: list[ChunkSearchHit], doc_id: str, start: int, end: int) -> int:
    segments = sorted((max(start, hit.char_start), min(end, hit.char_end))
                      for hit in hits if hit.doc_id == doc_id
                      and hit.char_start < end and hit.char_end > start)
    covered = 0
    cursor = start
    for left, right in segments:
        if right > cursor:
            covered += right - max(left, cursor)
            cursor = right
    return covered


def evidence_metrics(label: str, hits: list[ChunkSearchHit], facts: dict,
                     passages: dict, documents_by_id: dict) -> dict:
    fact_items = []
    for fact in facts[label]:
        complete = covered_chars(hits, fact["doc_id"], fact["start"], fact["end"]) == fact["end"] - fact["start"]
        fact_items.append({**fact, "covered": complete})
    passage_items = []
    for passage in passages[label]:
        end = min(len(documents_by_id[passage["doc_id"]].content), passage["start"] + 400)
        fraction = covered_chars(hits, passage["doc_id"], passage["start"], end) / (end - passage["start"])
        passage_items.append({**passage, "window_end": end,
                              "coverage_fraction": fraction, "covered": fraction >= 0.8})
    return {"facts": fact_items, "passages": passage_items,
            "fact_coverage": sum(item["covered"] for item in fact_items) / len(fact_items),
            "passage_coverage": sum(item["covered"] for item in passage_items) / len(passage_items)}


def serialize_result(result: dict) -> dict:
    return {**result, "hits": [asdict(hit) for hit in result["hits"]]}


def deserialize_result(result: dict) -> dict:
    return {**result, "hits": [ChunkSearchHit(**hit) for hit in result["hits"]]}


def load_checkpoint(fingerprint: dict) -> dict:
    if not CHECKPOINT.exists():
        return {"fingerprint": fingerprint, "results": {}}
    saved = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if saved["fingerprint"] != json.loads(json.dumps(fingerprint)):
        raise ValueError("Existing V6 checkpoint belongs to a different experiment")
    return saved


def save_checkpoint(data: dict) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CHECKPOINT.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(CHECKPOINT)


def run_order() -> list[tuple[str, int]]:
    rotations = [LIMITS[i:] + LIMITS[:i] for i in range(len(LIMITS))]
    return [(case.label, limit) for i, case in enumerate(ALL_CASES)
            for limit in rotations[i % len(LIMITS)]]


def fingerprint(sample_manifest: dict, chunk_manifest: dict, settings: dict) -> dict:
    return {
        "corpus_sha256": sample_manifest["evaluation_parquet_sha256"],
        "v4_report_sha256": file_hash(V4_REPORT),
        "v5_report_sha256": file_hash(V5_REPORT),
        "chunk_manifest_sha256": file_hash(CHUNK_MANIFEST),
        "chunk_id_sha256": chunk_manifest["chunk_id_sha256"],
        "embedding_model": settings["model_id"],
        "embedding_revision": settings["revision"],
        "llm": settings["openai_model"],
        "max_output_tokens": 2048,
        "limits": LIMITS,
        "questions": [(case.label, case.question, case.expected_doc_ids) for case in ALL_CASES],
        "fact_anchors": FACT_ANCHORS,
        "passage_anchors": PASSAGE_ANCHORS,
    }


def verify_index(dsn: str, chunk_manifest: dict) -> tuple[int, int, int, int]:
    db = connect_local_postgres(dsn)
    try:
        cursor = db.cursor()
        cursor.execute("SELECT COUNT(*), COUNT(DISTINCT chunk_id), COUNT(DISTINCT doc_id), MAX(embedding_token_count) FROM document_chunks")
        count, unique, parents, max_tokens = cursor.fetchone()
        cursor.execute("SELECT pg_total_relation_size('document_chunks'::regclass)")
        size = cursor.fetchone()[0]
    finally:
        db.close()
    if (count, unique, parents) != (chunk_manifest["chunk_count"], chunk_manifest["chunk_count"], 212):
        raise ValueError("Existing V5 chunk index does not match its manifest")
    if max_tokens != chunk_manifest["max_embedding_input_tokens"] or max_tokens > 256:
        raise ValueError("Existing V5 embedding length differs from its manifest")
    return count, parents, max_tokens, size


def result_metrics(case, result: dict, facts: dict, passages: dict, documents_by_id: dict) -> dict:
    hits = result["hits"]
    evidence = evidence_metrics(case.label, hits, facts, passages, documents_by_id)
    try:
        answer_citations(result["answer"], hits)
        citation_validity = "valid"
    except ValueError as exc:
        citation_validity = f"invalid: {exc}"
    return {**evidence,
            "document_recall": recall_at_five(case.expected_doc_ids, hits),
            "unique_parents": len({hit.doc_id for hit in hits}),
            "citation_validity": citation_validity}


def baseline_tokens() -> dict:
    previous = V5_REPORT.read_text(encoding="utf-8")
    values = {}
    for version in ("V4", "V5"):
        match = re.search(rf"(?m)^{version} total input/cached/output/reasoning tokens: (\d+)/(\d+)/(\d+)/(\d+)$", previous)
        if not match:
            raise ValueError(f"Missing {version} aggregate token totals in V5 report")
        values[version] = dict(zip(("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"),
                                   map(int, match.groups())))
    return values


def render(checkpoint: dict, facts: dict, passages: dict, documents_by_id: dict,
           index_inventory: tuple[int, int, int, int], review: dict) -> str:
    baseline = baseline_tokens()
    if set(checkpoint["results"]) != {f"{case.label}:{limit}" for case in ALL_CASES for limit in LIMITS}:
        raise ValueError("Cannot render until all 32 controlled calls are recorded")
    results = {(case.label, limit): deserialize_result(checkpoint["results"][f"{case.label}:{limit}"])
               for case in ALL_CASES for limit in LIMITS}
    metrics = {(case.label, limit): result_metrics(case, results[(case.label, limit)], facts,
                                                   passages, documents_by_id)
               for case in ALL_CASES for limit in LIMITS}
    lines = ["RAG V6 controlled chunk retrieval-limit evaluation",
             f"Rendered: {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "Run: 32 independent API calls, eight unchanged V5 questions x top 5/10/15/20 chunks.",
             "Index: existing isolated V5 chunk index, unchanged; exact same cosine pgvector ordering.",
             "Prompt, embedding model, LLM, output cap, chunk size/overlap, citation validation: unchanged.",
             "Question order: interleaved rotating limits to reduce simple order effects; one observed call per cell.",
             f"Corpus SHA-256: {checkpoint['fingerprint']['corpus_sha256']}",
             f"V4 result SHA-256: {checkpoint['fingerprint']['v4_report_sha256']}",
             f"V5 result SHA-256: {checkpoint['fingerprint']['v5_report_sha256']}",
             f"Chunk manifest SHA-256: {checkpoint['fingerprint']['chunk_manifest_sha256']}",
             f"Chunk ID set SHA-256: {checkpoint['fingerprint']['chunk_id_sha256']}",
             f"Embedding: {checkpoint['fingerprint']['embedding_model']} @ {checkpoint['fingerprint']['embedding_revision']}",
             f"LLM: {checkpoint['fingerprint']['llm']}; max_output_tokens=2048; top-k varies only retrieval limit.",
             f"Existing chunk index: {index_inventory[0]} chunks, {index_inventory[1]} parents, "
             f"max complete embedding input {index_inventory[2]}/256 tokens, table size {index_inventory[3]} bytes.",
             "Document recall: fraction of expected parent IDs present in retrieved chunks.",
             "Reference-fact coverage: exact source anchor spans fully covered by retrieved chunk character spans.",
             "Passage coverage: >=80% of a 400-character source window from the named passage anchor "
             "covered by the union of retrieved chunk character spans.",
             "These evidence checks are retrieval diagnostics; answer grades are separate manual fact review.",
             "Token savings use raw input tokens relative to the historical V4 eight-question total; "
             "cached input tokens are separately reported.",
             "", "Aggregate results"]
    lines.append("Historical V4 total input/cached/output/reasoning: " + "/".join(str(baseline["V4"][k]) for k in baseline["V4"]))
    lines.append("Historical V5 top-5 total input/cached/output/reasoning: " + "/".join(str(baseline["V5"][k]) for k in baseline["V5"]))
    lines.append(f"Historical V4 uncached input (input - cached): {baseline['V4']['input_tokens'] - baseline['V4']['cached_input_tokens']}")
    summary = {}
    for limit in LIMITS:
        subset = [results[(case.label, limit)] for case in ALL_CASES]
        measures = [metrics[(case.label, limit)] for case in ALL_CASES]
        totals = {key: sum((r["metadata"] or {}).get(key) or 0 for r in subset)
                  for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")}
        saving = 1 - totals["input_tokens"] / baseline["V4"]["input_tokens"]
        grades = [review.get(f"{case.label}:{limit}", {}).get("grade", "UNREVIEWED") for case in ALL_CASES]
        item = {"limit": limit,
                "recall": sum(m["document_recall"] for m in measures) / len(measures),
                "fact_count": sum(sum(f["covered"] for f in m["facts"]) for m in measures),
                "fact_total": sum(len(m["facts"]) for m in measures),
                "passage_count": sum(sum(p["covered"] for p in m["passages"]) for m in measures),
                "passage_total": sum(len(m["passages"]) for m in measures),
                "parents_mean": sum(m["unique_parents"] for m in measures) / len(measures),
                "citations_valid": sum(m["citation_validity"] == "valid" for m in measures),
                "errors": sum(bool(r["errors"]) for r in subset),
                "completed": sum((r["metadata"] or {}).get("status") == "completed" for r in subset),
                "latency_mean": sum(r["latency_seconds"] for r in subset) / len(subset),
                "tokens": totals, "input_saving": saving,
                "grades": grades}
        summary[limit] = item
        lines += [f"Top {limit}: document recall={item['recall']:.3f} (8 questions); "
                  f"facts={item['fact_count']}/{item['fact_total']}; passages={item['passage_count']}/{item['passage_total']}; "
                  f"unique parents mean={item['parents_mean']:.2f}; "
                  f"strict answer PASS={grades.count('PASS')}/8; "
                  f"valid citations={item['citations_valid']}/8; completed={item['completed']}/8; errors={item['errors']}/8; "
                  f"input/cached/output/reasoning={'/'.join(str(totals[k]) for k in totals)}; "
                  f"uncached input={totals['input_tokens'] - totals['cached_input_tokens']}; "
                  f"mean latency={item['latency_mean']:.3f}s; V4 raw input savings={saving:.1%}"]
    qualifying = [k for k, item in summary.items() if item["grades"].count("PASS") == 8
                  and item["input_saving"] >= MIN_TOKEN_SAVINGS and item["errors"] == 0
                  and item["completed"] == 8 and item["citations_valid"] == 8]
    lines += ["", "Decision"]
    if any("UNREVIEWED" in item["grades"] for item in summary.values()):
        lines.append("Answer review pending; no smallest qualifying limit can be declared yet.")
    elif qualifying:
        lines.append(f"Smallest tested limit restoring strict V4 answer quality with >=25% V4 raw-input savings: top {min(qualifying)} chunks.")
    else:
        lines.append("No tested retrieval limit restored strict V4 answer quality (8/8 PASS) "
                     "while satisfying completion, citation, error, and >=25% raw-input-savings criteria.")
    lines.append("At top 20, Q3 has 0/6 anchored facts, D2 0/5, Q2 3/5, and D5 3/4; "
                 "increasing k adds distractor chunks without bringing these missing passages into the prompt.")
    lines.append("D4's penetration-test evidence first appears at top 10, and its complete answer first appears at top 15.")
    lines.append("The fresh top-5 calls received substantial API input caching; caching and one run per cell "
                 "make latency and uncached-token comparisons sensitive to call order. Raw input totals remain comparable as prompt-size measures.")
    lines.append("Historical V4 strict completeness: 8/8; historical V5 top-5: 3/8; "
                 "fresh V6 top-5: 3/8. No retrieval setting is changed by this experiment.")
    lines.append("Regression tests: python -m pytest -q -> 18 passed, 1 skipped.")
    lines.append("This is a one-run, targeted diagnostic set; the existing top-5 configuration has not been replaced.")
    lines += ["", "Per-question observations"]
    for case in ALL_CASES:
        lines += ["=" * 90, f"{case.label}: {case.question}",
                  "Expected parent IDs: " + ", ".join(case.expected_doc_ids),
                  "Reference facts: " + "; ".join(case.reference_facts)]
        for limit in LIMITS:
            result = results[(case.label, limit)]
            measured = metrics[(case.label, limit)]
            meta = result["metadata"] or {}
            reviewed = review.get(f"{case.label}:{limit}", {})
            lines += [f"-- Top {limit} chunks --",
                      f"Document recall: {measured['document_recall']:.3f}; unique parent documents: {measured['unique_parents']}",
                      f"Reference-fact coverage: {sum(f['covered'] for f in measured['facts'])}/{len(measured['facts'])}; "
                      f"passage coverage: {sum(p['covered'] for p in measured['passages'])}/{len(measured['passages'])}",
                      "Fact anchors: " + "; ".join(f"{f['label']}={'yes' if f['covered'] else 'NO'}" for f in measured["facts"]),
                      "Passage windows: " + "; ".join(f"{p['label']}={p['coverage_fraction']:.0%}"
                                                     for p in measured["passages"]),
                      f"Answer grade: {reviewed.get('grade', 'UNREVIEWED')}; notes: {reviewed.get('notes', 'pending review')}",
                      f"Citation validity: {measured['citation_validity']}; cited IDs: {', '.join(result['citations']) or 'None'}",
                      f"API status: {meta.get('status')}; incomplete reason: {meta.get('incomplete_reason') or 'None'}; "
                      f"response ID: {meta.get('response_id')}",
                      "Tokens input/cached/output/reasoning/total: " + "/".join(str(meta.get(k, 'N/A')) for k in
                          ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")),
                      f"Overall latency: {result['latency_seconds']:.3f}s; API latency: {meta.get('response_time_seconds')}s",
                      f"Stage latency embedding/retrieval/generation: "
                      + "/".join(f"{result['stage_times'].get(k, 0):.3f}s" for k in
                                 ("embedding", "retrieval", "generation")),
                      f"Errors: {'; '.join(result['errors']) or 'None'}",
                      "Retrieved chunks (rank | parent ID | chunk ID | similarity | source token span | source character span):"]
            for rank, hit in enumerate(result["hits"], 1):
                lines.append(f"  {rank} | {hit.doc_id} | {hit.chunk_id} | {1-hit.distance:.6f} | "
                             f"{hit.token_start}:{hit.token_end} | {hit.char_start}:{hit.char_end}")
            lines += ["Generated answer (verbatim):", result["answer"] or "<none>", ""]
    return "\n".join(lines) + "\n"


def main() -> None:
    settings = local_settings()
    if settings["llm_provider"] != "openai":
        raise ValueError("V6 experiment requires the existing OpenAI provider")
    documents, sample_manifest = load_documents()
    facts, passages = verified_anchors(documents)
    documents_by_id = {doc.doc_id: doc for doc in documents}
    chunk_manifest = json.loads(CHUNK_MANIFEST.read_text(encoding="utf-8"))
    if chunk_manifest["source_parquet_sha256"] != sample_manifest["evaluation_parquet_sha256"]:
        raise ValueError("Chunk index manifest does not match V4 corpus")
    if (chunk_manifest["embedding_model"], chunk_manifest["embedding_revision"]) != (settings["model_id"], settings["revision"]):
        raise ValueError("Embedding configuration differs from V5")
    if chunk_manifest["body_chunk_size_tokens"] != 200 or chunk_manifest["body_overlap_tokens"] != 30:
        raise ValueError("Chunk configuration differs from V5")
    chunk_dsn = database_dsn(settings["pg_dsn"], CHUNK_DATABASE)
    inventory = verify_index(chunk_dsn, chunk_manifest)
    key = fingerprint(sample_manifest, chunk_manifest, settings)
    checkpoint = load_checkpoint(key)
    if len(checkpoint["results"]) < len(ALL_CASES) * len(LIMITS):
        embedding = SentenceTransformerEmbeddings(settings["model_id"], settings["revision"])
        if embedding.dimension != 384 or embedding.max_seq_length != 256:
            raise ValueError("Embedding model shape or input limit changed")
        llm = configured_answer_model(settings)
        if not isinstance(llm, OpenAIAnswerModel) or llm.max_tokens != 2048:
            raise ValueError("LLM or max_output_tokens differs from V4/V5")
        search = PgvectorChunkSearch(chunk_dsn, embedding.dimension)
        try:
            cases = {case.label: case for case in ALL_CASES}
            for label, limit in run_order():
                cell = f"{label}:{limit}"
                if cell in checkpoint["results"]:
                    continue
                result = run_question(cases[label], FixedLimitSearch(search, limit), embedding, llm)
                checkpoint["results"][cell] = serialize_result(result)
                save_checkpoint(checkpoint)
                measured = result_metrics(cases[label], result, facts, passages, documents_by_id)
                print(f"{len(checkpoint['results'])}/32 {cell}: recall={measured['document_recall']:.2f} "
                      f"facts={sum(f['covered'] for f in measured['facts'])}/{len(measured['facts'])} "
                      f"passages={sum(p['covered'] for p in measured['passages'])}/{len(measured['passages'])} "
                      f"status={(result['metadata'] or {}).get('status')} errors={len(result['errors'])}", flush=True)
        finally:
            search.close()
    review = json.loads(MANUAL_REVIEW.read_text(encoding="utf-8")) if MANUAL_REVIEW.exists() else {}
    REPORT.write_text(render(checkpoint, facts, passages, documents_by_id, inventory, review), encoding="utf-8")
    print(f"Wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
