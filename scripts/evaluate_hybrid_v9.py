"""EAR-6 four-way retrieval evaluation on original and frozen held-out questions.

Run: python scripts/evaluate_hybrid_v9.py
Results are checkpointed after each independent OpenAI call under ignored
derived data. Ground-truth anchors are used only after retrieval and generation.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from enterprise_rag.chunk_search import PgvectorChunkSearch
from enterprise_rag.hybrid_search import PgvectorHybridSearch
from enterprise_rag.providers import (
    AnswerGenerationStatusError, AzuriteBlobStorage, OpenAIAnswerModel,
    PgvectorSearch, SearchHit, SentenceTransformerEmbeddings, answer_citations,
    configured_answer_model, connect_local_postgres, local_settings,
)
from scripts.evaluate_chunks_v5 import ALL_CASES, CHUNK_DATABASE, load_documents
from scripts.evaluate_coverage import CONTAINER, DATABASE, database_dsn, file_hash
from scripts.evaluate_chunk_limits_v6 import (
    CHUNK_MANIFEST, V4_REPORT, V5_REPORT, REPORT as V6_REPORT,
    baseline_tokens, verified_anchors, verify_index,
)
from scripts.evaluate_context_v7 import REPORT as V7_REPORT
from scripts.evaluate_balanced_v8 import REPORT as V8_REPORT, BalancedSearch
from scripts.heldout_v9 import HELDOUT_CASES, verify_heldout


MODES = ("v4_vector", "v8_vector", "lexical", "hybrid_rrf")
CASES = ALL_CASES + HELDOUT_CASES
WORK_DIR = ROOT / "data/derived/hybrid_evaluation_v9"
CHECKPOINT = WORK_DIR / "checkpoint.json"
REVIEW = WORK_DIR / "manual_review.json"
TEST_RESULT = WORK_DIR / "test_result.json"
REPORT = ROOT / "rag_test_results_v9.txt"
BUDGET = 6000
CANDIDATES = 20
RRF_K = 60


class QuestionBackend:
    """Pass only question and query vector into a configured chunk retriever."""

    def __init__(self, retriever: PgvectorHybridSearch, question: str):
        self.retriever = retriever
        self.question = question

    def search(self, vector, *, limit=5):
        return self.retriever.search(self.question, vector, limit=limit)


def anchor_sets(documents):
    original_facts, original_passages = verified_anchors(documents)
    heldout = verify_heldout(documents)
    facts = {**original_facts, **heldout}
    passages = {**original_passages,
                **{label: [items[-1]] for label, items in heldout.items()}}
    return facts, passages


def fingerprint(sample_manifest, chunk_manifest, settings, max_chars):
    return {
        "corpus_sha256": sample_manifest["evaluation_parquet_sha256"],
        "chunk_manifest_sha256": file_hash(CHUNK_MANIFEST),
        "chunk_ids_sha256": chunk_manifest["chunk_id_sha256"],
        "holdout_definition_sha256": file_hash(ROOT / "scripts/heldout_v9.py"),
        "v4_v5_v6_v7_v8_sha256": [file_hash(path) for path in
                                   (V4_REPORT, V5_REPORT, V6_REPORT, V7_REPORT, V8_REPORT)],
        "embedding_model": settings["model_id"], "embedding_revision": settings["revision"],
        "llm": settings["openai_model"], "max_output_tokens": 2048,
        "per_hit_char_cap": max_chars, "context_proxy_budget": BUDGET,
        "candidate_pool": CANDIDATES, "rrf_k": RRF_K,
        "modes": MODES,
        "questions": [(case.label, case.question, case.expected_doc_ids) for case in CASES],
    }


def load_checkpoint(key):
    if not CHECKPOINT.exists():
        return {"fingerprint": key, "results": {}}
    saved = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if saved["fingerprint"] != json.loads(json.dumps(key)):
        raise ValueError("Existing V9 checkpoint belongs to a different experiment")
    return saved


def save_checkpoint(data):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    temp = CHECKPOINT.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(CHECKPOINT)


def run_order():
    rotations = [MODES[i:] + MODES[:i] for i in range(len(MODES))]
    return [(case.label, mode) for index, case in enumerate(CASES)
            for mode in rotations[index % len(MODES)]]


def run_case(question, mode, embedding, llm, document_search, chunk_searches, dsn, storage):
    """One independent answer call; lexical-only does not compute an embedding."""
    started = perf_counter()
    result = {"answer": "", "hits": [], "seed_hits": [], "trace": [], "allocations": [],
              "excluded": [], "context_tokens": None, "citations": [], "errors": [],
              "metadata": None, "stage_times": {}, "latency_seconds": None}
    try:
        vector = None
        if mode != "lexical":
            tick = perf_counter()
            vector = embedding.encode([question])[0]
            result["stage_times"]["embedding"] = perf_counter() - tick
        tick = perf_counter()
        if mode == "v4_vector":
            hits = document_search.search(vector, limit=5)
        else:
            retriever = chunk_searches[{"v8_vector": "vector", "lexical": "lexical",
                                        "hybrid_rrf": "hybrid"}[mode]]
            adapter = BalancedSearch(QuestionBackend(retriever, question), dsn, storage,
                                     embedding.tokenizer, mode, BUDGET,
                                     llm.max_chars_per_hit)
            hits = adapter.search(vector, limit=5)
            result["seed_hits"] = [asdict(hit) for hit in adapter.seeds]
            result["trace"] = [asdict(item) for item in retriever.last_trace]
            result["allocations"] = [asdict(item) for item in adapter.selection.allocations]
            result["excluded"] = [asdict(item) for item in adapter.selection.excluded]
            result["context_tokens"] = adapter.selection.context_tokens
        result["stage_times"]["retrieval"] = perf_counter() - tick
        result["hits"] = [asdict(hit) for hit in hits]
        if not hits:
            raise ValueError("No documents retrieved")
        tick = perf_counter()
        try:
            result["answer"] = llm.answer(question, hits)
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
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["latency_seconds"] = perf_counter() - started
    return result


def prompt_intervals(result, mode, max_chars):
    if mode == "v4_vector":
        return [(hit["doc_id"], 0, min(len(hit["content"]), max_chars)) for hit in result["hits"]]
    return [(hit["doc_id"], hit["char_start"], hit["char_end"]) for hit in result["hits"]]


def covered(intervals, doc_id, start, end):
    pieces = sorted((max(start, left), min(end, right)) for name, left, right in intervals
                    if name == doc_id and left < end and right > start)
    cursor = start
    count = 0
    for left, right in pieces:
        if right > cursor:
            count += right - max(cursor, left)
            cursor = right
    return count


def evaluate_metrics(case, result, mode, facts, passages, by_id, max_chars):
    intervals = prompt_intervals(result, mode, max_chars)
    parents = {doc_id for doc_id, _, _ in intervals}
    fact_items = [{**anchor, "covered": covered(intervals, anchor["doc_id"],
                                                 anchor["start"], anchor["end"])
                                  == anchor["end"] - anchor["start"]}
                  for anchor in facts[case.label]]
    passage_items = []
    for anchor in passages[case.label]:
        end = min(len(by_id[anchor["doc_id"]].content), anchor["start"] + 400)
        fraction = covered(intervals, anchor["doc_id"], anchor["start"], end) / (end - anchor["start"])
        passage_items.append({**anchor, "fraction": fraction, "covered": fraction >= 0.8})
    hits = [SearchHit(hit["doc_id"], hit["chunk_id"], hit["source_type"],
                      hit["title"], hit["content"], hit["distance"])
            for hit in result["hits"]]
    try:
        answer_citations(result["answer"], hits)
        citation = "valid"
    except ValueError as exc:
        citation = f"invalid: {exc}"
    return {"document_recall": len(parents & set(case.expected_doc_ids)) / len(case.expected_doc_ids),
            "unique_parents": len(parents), "facts": fact_items, "passages": passage_items,
            "citation_validity": citation}


def summarize(cases, modes, results, metrics, review, v4_input):
    summary = {}
    for suite_name, subset in (("original", ALL_CASES), ("heldout", HELDOUT_CASES), ("all", CASES)):
        for mode in modes:
            rows = [results[(case.label, mode)] for case in subset]
            measures = [metrics[(case.label, mode)] for case in subset]
            grades = [review.get(f"{case.label}:{mode}", {}).get("grade", "UNREVIEWED")
                      for case in subset]
            tokens = {key: sum((row["metadata"] or {}).get(key) or 0 for row in rows)
                      for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")}
            summary[(suite_name, mode)] = {
                "pass": grades.count("PASS"), "grades": grades,
                "recall": sum(item["document_recall"] for item in measures) / len(measures),
                "facts": sum(sum(f["covered"] for f in item["facts"]) for item in measures),
                "fact_total": sum(len(item["facts"]) for item in measures),
                "passages": sum(sum(p["covered"] for p in item["passages"]) for item in measures),
                "passage_total": sum(len(item["passages"]) for item in measures),
                "parents": sum(item["unique_parents"] for item in measures) / len(measures),
                "tokens": tokens,
                "latency": sum(row["latency_seconds"] for row in rows) / len(rows),
                "citations": sum(item["citation_validity"] == "valid" for item in measures),
                "completed": sum((row["metadata"] or {}).get("status") == "completed" for row in rows),
                "errors": sum(bool(row["errors"]) for row in rows),
            }
    return summary


def verify_saved_contexts(results, documents):
    """Confirm saved chunk contexts use ordered, non-overlapping source spans."""
    by_id = {doc.doc_id: doc for doc in documents}
    for case in CASES:
        for mode in MODES:
            result = results[(case.label, mode)]
            if mode == "v4_vector":
                continue
            if result["context_tokens"] is None or result["context_tokens"] > BUDGET:
                raise ValueError(f"Context budget exceeded for {case.label}:{mode}")
            by_parent = {}
            for hit in result["hits"]:
                parent = by_id[hit["doc_id"]]
                start, end = hit["char_start"], hit["char_end"]
                if not 0 <= start < end <= len(parent.content) or hit["content"] != parent.content[start:end]:
                    raise ValueError(f"Saved context differs from source for {case.label}:{mode}")
                by_parent.setdefault(hit["doc_id"], []).append((start, end))
            for spans in by_parent.values():
                if spans != sorted(spans) or any(left[1] > right[0]
                                                 for left, right in zip(spans, spans[1:])):
                    raise ValueError(f"Overlapping or unordered context for {case.label}:{mode}")


def render(checkpoint, documents, facts, passages, review, index_inventory):
    if set(checkpoint["results"]) != {f"{case.label}:{mode}" for case in CASES for mode in MODES}:
        raise ValueError("V9 report requires all 64 independent calls")
    by_id = {doc.doc_id: doc for doc in documents}
    results = {(case.label, mode): checkpoint["results"][f"{case.label}:{mode}"]
               for case in CASES for mode in MODES}
    verify_saved_contexts(results, documents)
    max_chars = checkpoint["fingerprint"]["per_hit_char_cap"]
    metrics = {(case.label, mode): evaluate_metrics(case, results[(case.label, mode)],
                                                     mode, facts, passages, by_id, max_chars)
               for case in CASES for mode in MODES}
    summary = summarize(CASES, MODES, results, metrics, review, baseline_tokens()["V4"]["input_tokens"])
    key = checkpoint["fingerprint"]
    lines = ["EAR-6 RAG V9 PostgreSQL full-text and reciprocal-rank-fusion evaluation",
             f"Rendered: {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "64 independent OpenAI calls: 16 questions x four retrieval strategies. The original eight "
             "and eight previously unused held-out questions are evaluated separately.",
             "Strategies: V4 whole-document vector top 5; V8 chunk-vector top 5 + balanced6000; "
             "PostgreSQL lexical top 5 + balanced6000; equal-weight RRF of top-20 vector and top-20 "
             "lexical chunks (k=60), top 5 + balanced6000.",
             "PostgreSQL FTS uses English to_tsvector over title+content and ts_rank_cd. Natural-language "
             "questions are converted to OR terms, with English stemming and stopword handling by PostgreSQL. "
             "This is not Azure BM25 or Azure semantic ranking.",
             "The only index addition is a GIN expression index on existing document_chunks; no rows, "
             "embeddings, chunking, LLM, prompt, output cap, or default retrieval setting changed.",
             "Chunk strategies reuse V8's 6000-token proxy budget, Azurite parent documents, parent allocation, "
             "overlap deduplication, citation validation, response-completion handling, and generation metadata.",
             "Lexical-only does not compute a query embedding. V4 retains its original whole-document "
             "prompt behavior and per-hit 12000-character cap.",
             "Held-out selection: first eight non-target documents with >2200 source characters after "
             "SHA-256('EAR-6-heldout-v1:' + doc_id) sort; questions and anchors frozen in scripts/heldout_v9.py "
             "before V9 retrieval runs. They share the 212-document index but not prior question sets.",
             f"Held-out definition SHA-256: {key['holdout_definition_sha256']}",
             f"Corpus SHA-256: {key['corpus_sha256']}; chunk manifest SHA-256: {key['chunk_manifest_sha256']}",
             "V4–V8 report SHA-256: " + "/".join(key["v4_v5_v6_v7_v8_sha256"]),
             f"Embedding: {key['embedding_model']} @ {key['embedding_revision']}; "
             f"LLM: {key['llm']}; output cap {key['max_output_tokens']}; "
             f"context proxy budget {key['context_proxy_budget']}",
             f"Index rows: {index_inventory['chunks']} chunks / {index_inventory['parents']} parents; "
             f"FTS index bytes: {index_inventory['fts_bytes']}; "
             f"total chunk table/index bytes: {index_inventory['chunk_total_bytes']}; "
             f"V4 whole-doc index rows: {index_inventory['v4_documents']}",
             "Reference anchors are evaluation-only. Fact coverage requires complete source-anchor characters "
             "in prompt context; passage coverage requires >=80% of a 400-character source window. "
             "V4 coverage accounts for its per-hit character cap.",
             "", "Aggregate comparison"]
    for suite_name, subset in (("original", ALL_CASES), ("heldout", HELDOUT_CASES), ("all", CASES)):
        lines.append(f"{suite_name} ({len(subset)} questions):")
        for mode in MODES:
            item = summary[(suite_name, mode)]
            t = item["tokens"]
            lines.append(f"  {mode}: strict PASS {item['pass']}/{len(subset)}; "
                         f"document recall {item['recall']:.3f}; facts {item['facts']}/{item['fact_total']}; "
                         f"passages {item['passages']}/{item['passage_total']}; "
                         f"mean unique parents {item['parents']:.2f}; "
                         f"input/cached/output/reasoning {t['input_tokens']}/{t['cached_input_tokens']}/"
                         f"{t['output_tokens']}/{t['reasoning_tokens']}; "
                         f"mean latency {item['latency']:.3f}s; valid citations {item['citations']}/{len(subset)}; "
                         f"completed {item['completed']}/{len(subset)}; errors {item['errors']}/{len(subset)}")
    if all("UNREVIEWED" not in item["grades"] for item in summary.values()):
        lines.append("Quality judgments are manual against the frozen reference facts; one run per cell "
                     "does not measure generation variance. No strategy was selected as the new default.")
    else:
        lines.append("Manual answer review pending. No strategy has been selected as the new default.")
    v4 = summary[("all", "v4_vector")]
    v8 = summary[("all", "v8_vector")]
    hybrid = summary[("all", "hybrid_rrf")]
    lines += ["", "Observed findings",
              f"Hybrid used {hybrid['tokens']['input_tokens']} input tokens, "
              f"{(1 - hybrid['tokens']['input_tokens'] / v4['tokens']['input_tokens']):.1%} "
              "fewer than V4 and "
              f"{(1 - hybrid['tokens']['input_tokens'] / v8['tokens']['input_tokens']):.1%} "
              "fewer than V8 across the 16 calls. These are raw API input tokens, including cached input.",
              "On held-out H3, lexical-only omitted the authzMapper source and answered 'I don't know'; "
              "RRF recovered the source. V4, V8, and RRF still omitted the KMS key ARN condition "
              "although that source text was present in their prompts.",
              "On original D4, all three chunk-context answers omitted the security-gate network diagram, "
              "scoped access list, and KMS proof despite those source passages being present in the prompts. "
              "The V4 answer included them. Retrieval recall alone therefore overstates answer completeness.",
              "All H5 answers gave the correct Go SDK cause and workaround with a complete document citation. "
              "The existing citation validator rejected literal Go [] syntax as a malformed citation; "
              "this is a validator false positive, reported as an error without changing validation.",
              "All 64 API responses completed. A single generation per cell and small held-out set "
              "do not establish a statistically reliable latency or quality win. The default remains unchanged."]
    lines.append("Post-run context audit: all chunk contexts matched exact source spans, stayed within "
                 "6000 proxy tokens, and had source-ordered, non-overlapping spans per parent.")
    lines += ["", "Per-question results"]
    for case in CASES:
        suite = "heldout" if case.label.startswith("H") else "original"
        lines += ["=" * 92, f"{case.label} ({suite}): {case.question}",
                  "Expected parent IDs (evaluation only): " + ", ".join(case.expected_doc_ids),
                  "Reference facts (evaluation only): " + "; ".join(case.reference_facts)]
        for mode in MODES:
            result = results[(case.label, mode)]
            measure = metrics[(case.label, mode)]
            meta = result["metadata"] or {}
            grade = review.get(f"{case.label}:{mode}", {})
            lines += [f"-- {mode} --",
                      f"Answer grade: {grade.get('grade', 'UNREVIEWED')}; notes: {grade.get('notes', 'pending review')}",
                      f"Document recall: {measure['document_recall']:.3f}; unique parents: {measure['unique_parents']}; "
                      f"context proxy tokens: {result['context_tokens']}",
                      f"Fact coverage: {sum(f['covered'] for f in measure['facts'])}/{len(measure['facts'])}; "
                      f"passage coverage: {sum(p['covered'] for p in measure['passages'])}/{len(measure['passages'])}",
                      "Fact anchors: " + "; ".join(f"{f['label']}={'yes' if f['covered'] else 'NO'}" for f in measure["facts"]),
                      "Passage windows: " + "; ".join(f"{p['label']}={p['fraction']:.0%}" for p in measure["passages"]),
                      f"Citation validity: {measure['citation_validity']}; "
                      f"cited IDs: {', '.join(result['citations']) or 'None'}",
                      f"API response ID/status/incomplete reason: {meta.get('response_id')}/{meta.get('status')}/"
                      f"{meta.get('incomplete_reason') or 'None'}",
                      "Tokens input/cached/output/reasoning/total: " + "/".join(str(meta.get(k)) for k in
                          ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")),
                      f"Overall latency: {result['latency_seconds']:.3f}s; API latency: {meta.get('response_time_seconds')}s",
                      "Stage latency embedding/retrieval/generation: " + "/".join(
                          f"{result['stage_times'].get(k, 0):.3f}s" for k in ("embedding", "retrieval", "generation")),
                      f"Errors: {'; '.join(result['errors']) or 'None'}"]
            if result["trace"]:
                lines.append("Seed retrieval (rank | parent | chunk | vector rank/similarity | "
                             "lexical rank/score | RRF score):")
                for item in result["trace"]:
                    lines.append(f"  {item['final_rank']} | {item['doc_id']} | {item['chunk_id']} | "
                                 f"{item['vector_rank']}/{item['vector_similarity']} | "
                                 f"{item['lexical_rank']}/{item['lexical_score']} | {item['rrf_score']}")
            else:
                lines.append("Retrieved whole documents (rank | ID | similarity):")
                for rank, hit in enumerate(result["hits"], 1):
                    lines.append(f"  {rank} | {hit['doc_id']} | {1-hit['distance']:.6f}")
            if result["allocations"]:
                lines.append("Parent allocation (rank | ID | reserved/allocated proxy tokens | included/excluded chars):")
                for item in result["allocations"]:
                    lines.append(f"  {item['rank']} | {item['doc_id']} | "
                                 f"{item['reserved_tokens']}/{item['allocated_tokens']} | "
                                 f"{item['included_chars']}/{item['excluded_chars']}")
            lines.append(f"Excluded source spans: {len(result['excluded'])}")
            for item in result["excluded"]:
                lines.append(f"  {item['doc_id']} {item['char_start']}:{item['char_end']} "
                             f"{item['reason']} proxy_tokens={item['estimated_context_tokens']}")
            lines += ["Generated answer (verbatim):", result["answer"] or "<none>", ""]
    if TEST_RESULT.exists():
        test_result = json.loads(TEST_RESULT.read_text(encoding="utf-8"))
        lines.append(f"Regression tests: {test_result['command']} -> {test_result['outcome']}.")
    else:
        lines.append("Regression tests: pending final run.")
    return "\n".join(lines) + "\n"


def index_inventory(chunk_dsn, document_dsn):
    db = connect_local_postgres(chunk_dsn)
    try:
        cursor = db.cursor()
        cursor.execute("SELECT pg_relation_size('document_chunks_english_fts_idx'::regclass), "
                       "pg_total_relation_size('document_chunks'::regclass)")
        fts_bytes, chunk_total_bytes = cursor.fetchone()
    finally:
        db.close()
    db = connect_local_postgres(document_dsn)
    try:
        cursor = db.cursor()
        cursor.execute("SELECT COUNT(*) FROM document_vectors")
        v4_documents = cursor.fetchone()[0]
    finally:
        db.close()
    if v4_documents != 212:
        raise ValueError("Existing V4 document index is not the 212-document corpus")
    return {"fts_bytes": fts_bytes, "chunk_total_bytes": chunk_total_bytes,
            "v4_documents": v4_documents}


def main():
    settings = local_settings()
    if settings["llm_provider"] != "openai":
        raise ValueError("V9 requires the unchanged OpenAI answer provider")
    documents, sample_manifest = load_documents()
    facts, passages = anchor_sets(documents)
    by_id = {doc.doc_id: doc for doc in documents}
    chunk_manifest = json.loads(CHUNK_MANIFEST.read_text(encoding="utf-8"))
    if chunk_manifest["source_parquet_sha256"] != sample_manifest["evaluation_parquet_sha256"]:
        raise ValueError("Existing chunk index does not match the frozen corpus")
    if (chunk_manifest["embedding_model"], chunk_manifest["embedding_revision"]) != (
            settings["model_id"], settings["revision"]):
        raise ValueError("Embedding configuration changed")
    chunk_dsn = database_dsn(settings["pg_dsn"], CHUNK_DATABASE)
    document_dsn = database_dsn(settings["pg_dsn"], DATABASE)
    count, parents, max_tokens, _ = verify_index(chunk_dsn, chunk_manifest)
    if (count, parents, max_tokens) != (2532, 212, 231):
        raise ValueError("Frozen chunk index shape changed")
    import os
    max_chars = int(os.environ.get("OPENAI_CONTEXT_CHARS_PER_HIT", "12000"))
    key = fingerprint(sample_manifest, chunk_manifest, settings, max_chars)
    checkpoint = load_checkpoint(key)
    inventory = None
    if len(checkpoint["results"]) < len(CASES) * len(MODES):
        embedding = SentenceTransformerEmbeddings(settings["model_id"], settings["revision"])
        if embedding.dimension != 384 or embedding.max_seq_length != 256:
            raise ValueError("Embedding model dimensions or token limit changed")
        llm = configured_answer_model(settings)
        if not isinstance(llm, OpenAIAnswerModel) or llm.max_tokens != 2048 or llm.max_chars_per_hit != max_chars:
            raise ValueError("LLM or output/context cap changed")
        storage = AzuriteBlobStorage(settings["azurite"], container=CONTAINER)
        semantic = PgvectorChunkSearch(chunk_dsn, embedding.dimension)
        document_search = PgvectorSearch(document_dsn, embedding.dimension)
        chunk_searches = {}
        try:
            for strategy in ("vector", "lexical", "hybrid"):
                chunk_searches[strategy] = PgvectorHybridSearch(
                    chunk_dsn, semantic, strategy=strategy,
                    candidate_limit=CANDIDATES, rrf_k=RRF_K)
            inventory = index_inventory(chunk_dsn, document_dsn)
            inventory.update({"chunks": count, "parents": parents})
            case_by_label = {case.label: case for case in CASES}
            for label, mode in run_order():
                cell = f"{label}:{mode}"
                if cell in checkpoint["results"]:
                    continue
                case = case_by_label[label]
                result = run_case(case.question, mode, embedding, llm, document_search,
                                  chunk_searches, chunk_dsn, storage)
                checkpoint["results"][cell] = result
                save_checkpoint(checkpoint)
                measure = evaluate_metrics(case, result, mode, facts, passages, by_id, max_chars)
                print(f"{len(checkpoint['results'])}/64 {cell}: "
                      f"recall={measure['document_recall']:.2f} "
                      f"facts={sum(f['covered'] for f in measure['facts'])}/{len(measure['facts'])} "
                      f"passages={sum(p['covered'] for p in measure['passages'])}/{len(measure['passages'])} "
                      f"citation={measure['citation_validity']} "
                      f"status={(result['metadata'] or {}).get('status')} "
                      f"errors={len(result['errors'])}", flush=True)
        finally:
            for retriever in chunk_searches.values():
                retriever.close()
            document_search.close()
            semantic.close()
    if inventory is None:
        inventory = index_inventory(chunk_dsn, document_dsn)
        inventory.update({"chunks": count, "parents": parents})
    review = json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else {}
    REPORT.write_text(render(checkpoint, documents, facts, passages, review, inventory), encoding="utf-8")
    print(f"Wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
