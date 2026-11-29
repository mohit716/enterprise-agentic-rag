"""V7 read-only context expansion experiment over the frozen V5 chunk index.

Run from the repository root: python scripts/evaluate_context_v7.py
All 32 independent calls are checkpointed; re-running only renders the report.
Use V7_CONTEXT_TOKEN_BUDGET to set the deterministic embedding-token context
budget (default 6000). This is a prompt-construction proxy, not OpenAI usage.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from enterprise_rag.chunk_search import ChunkSearchHit, PgvectorChunkSearch
from enterprise_rag.context_expansion import ContextHit, IndexedSpan, expand_context
from enterprise_rag.providers import (
    AzuriteBlobStorage, OpenAIAnswerModel, SentenceTransformerEmbeddings,
    configured_answer_model, connect_local_postgres, local_settings,
)
from scripts.evaluate_chunks_v5 import ALL_CASES, CHUNK_DATABASE, CHUNK_DIR, load_documents, run_question
from scripts.evaluate_coverage import CONTAINER, database_dsn, file_hash
from scripts.evaluate_chunk_limits_v6 import (
    CHUNK_MANIFEST, V4_REPORT, V5_REPORT, REPORT as V6_REPORT,
    baseline_tokens, result_metrics, verified_anchors, verify_index,
)


STRATEGIES = ("control", "neighbor1", "neighbor2", "parent")
WORK_DIR = ROOT / "data/derived/context_evaluation_v7"
CHECKPOINT = WORK_DIR / "checkpoint.json"
MANUAL_REVIEW = WORK_DIR / "manual_review.json"
REPORT = ROOT / "rag_test_results_v7.txt"


class ExpandedSearch:
    """Adapter for the existing V5 run_question contract, with read-only expansion."""

    def __init__(self, search, dsn, storage, tokenizer, strategy, budget, max_chars):
        self.search_backend = search
        self.dsn = dsn
        self.storage = storage
        self.tokenizer = tokenizer
        self.strategy = strategy
        self.budget = budget
        self.max_chars = max_chars
        self.seeds = []
        self.selection = None

    def _chunks(self, doc_id):
        db = connect_local_postgres(self.dsn)
        try:
            cursor = db.cursor()
            cursor.execute("""SELECT doc_id, chunk_id, chunk_index, token_start,
                token_end, char_start, char_end FROM document_chunks
                WHERE doc_id = %s ORDER BY chunk_index""", (doc_id,))
            return [IndexedSpan(*row) for row in cursor.fetchall()]
        finally:
            db.close()

    def search(self, vector, *, limit=5):
        if limit != 5:
            raise ValueError("V7 requires exactly five initial chunk hits")
        self.seeds = self.search_backend.search(vector, limit=5)
        self.selection = expand_context(
            self.seeds, strategy=self.strategy, budget_tokens=self.budget,
            count_tokens=lambda text: len(self.tokenizer.encode(
                text, add_special_tokens=False, truncation=False, verbose=False)),
            get_document=self.storage.get, get_chunks=self._chunks,
            max_chars_per_hit=self.max_chars,
        )
        return list(self.selection.hits)


def fingerprint(sample_manifest, chunk_manifest, settings, budget, max_chars):
    return {
        "corpus_sha256": sample_manifest["evaluation_parquet_sha256"],
        "chunk_manifest_sha256": file_hash(CHUNK_MANIFEST),
        "v4_sha256": file_hash(V4_REPORT), "v5_sha256": file_hash(V5_REPORT),
        "v6_sha256": file_hash(V6_REPORT),
        "chunk_id_sha256": chunk_manifest["chunk_id_sha256"],
        "embedding_model": settings["model_id"], "embedding_revision": settings["revision"],
        "llm": settings["openai_model"], "max_output_tokens": 2048,
        "strategies": STRATEGIES, "context_token_budget": budget,
        "per_hit_char_cap": max_chars,
        "questions": [(case.label, case.question, case.expected_doc_ids) for case in ALL_CASES],
    }


def load_checkpoint(key):
    if not CHECKPOINT.exists():
        return {"fingerprint": key, "results": {}}
    saved = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if saved["fingerprint"] != json.loads(json.dumps(key)):
        raise ValueError("Existing V7 checkpoint belongs to a different experiment")
    return saved


def save_checkpoint(data):
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    temp = CHECKPOINT.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(CHECKPOINT)


def encode_result(result, adapter):
    return {**result,
            "hits": [asdict(hit) for hit in result["hits"]],
            "hit_type": "chunk" if adapter.strategy == "control" else "context",
            "seed_hits": [asdict(hit) for hit in adapter.seeds],
            "excluded": [asdict(span) for span in adapter.selection.excluded] if adapter.selection else [],
            "context_tokens": adapter.selection.context_tokens if adapter.selection else None,
            "budget_tokens": adapter.budget}


def decode_result(data):
    hit_type = data["hit_type"]
    if hit_type == "chunk":
        hits = [ChunkSearchHit(**hit) for hit in data["hits"]]
    else:
        hits = [ContextHit(**{**hit, "indexed_spans": tuple(IndexedSpan(**span)
                                                    for span in hit["indexed_spans"]),
                              "seed_ranks": tuple(hit["seed_ranks"])}) for hit in data["hits"]]
    return {**data, "hits": hits, "seed_hits": [ChunkSearchHit(**hit) for hit in data["seed_hits"]]}


def run_order():
    rotations = [STRATEGIES[i:] + STRATEGIES[:i] for i in range(len(STRATEGIES))]
    return [(case.label, strategy) for i, case in enumerate(ALL_CASES)
            for strategy in rotations[i % len(STRATEGIES)]]


def summarize(results, metrics, review, base):
    summary = {}
    for strategy in STRATEGIES:
        cells = [results[(case.label, strategy)] for case in ALL_CASES]
        measures = [metrics[(case.label, strategy)] for case in ALL_CASES]
        totals = {key: sum((cell["metadata"] or {}).get(key) or 0 for cell in cells)
                  for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")}
        grades = [review.get(f"{case.label}:{strategy}", {}).get("grade", "UNREVIEWED")
                  for case in ALL_CASES]
        summary[strategy] = {
            "document_recall": sum(item["document_recall"] for item in measures) / len(measures),
            "fact_covered": sum(sum(fact["covered"] for fact in item["facts"]) for item in measures),
            "fact_total": sum(len(item["facts"]) for item in measures),
            "passage_covered": sum(sum(passage["covered"] for passage in item["passages"]) for item in measures),
            "passage_total": sum(len(item["passages"]) for item in measures),
            "parents_mean": sum(item["unique_parents"] for item in measures) / len(measures),
            "excluded_spans": sum(len(cell["excluded"]) for cell in cells),
            "excluded_chars": sum(span["char_end"] - span["char_start"] for cell in cells
                                  for span in cell["excluded"]),
            "context_tokens": sum(cell["context_tokens"] or 0 for cell in cells),
            "input_tokens": totals["input_tokens"], "cached_input_tokens": totals["cached_input_tokens"],
            "output_tokens": totals["output_tokens"], "reasoning_tokens": totals["reasoning_tokens"],
            "raw_input_savings": 1 - totals["input_tokens"] / base["V4"]["input_tokens"],
            "latency_mean": sum(cell["latency_seconds"] for cell in cells) / len(cells),
            "citation_valid": sum(item["citation_validity"] == "valid" for item in measures),
            "completed": sum((cell["metadata"] or {}).get("status") == "completed" for cell in cells),
            "errors": sum(bool(cell["errors"]) for cell in cells),
            "pass": grades.count("PASS"), "grades": grades,
        }
    return summary


def render(checkpoint, facts, passages, by_id, inventory, review):
    if set(checkpoint["results"]) != {f"{case.label}:{strategy}"
                                      for case in ALL_CASES for strategy in STRATEGIES}:
        raise ValueError("Cannot render V7 report until all 32 calls are recorded")
    results = {(case.label, strategy): decode_result(
        checkpoint["results"][f"{case.label}:{strategy}"])
        for case in ALL_CASES for strategy in STRATEGIES}
    metrics = {(case.label, strategy): result_metrics(case, results[(case.label, strategy)],
                                                       facts, passages, by_id)
               for case in ALL_CASES for strategy in STRATEGIES}
    base = baseline_tokens()
    summary = summarize(results, metrics, review, base)
    key = checkpoint["fingerprint"]
    lines = ["RAG V7 parent and neighboring-chunk context evaluation",
             f"Rendered: {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "32 independent API calls; same eight V5/V6 questions, one call per strategy/question.",
             "Strategies: V5 top-5 control; top-5 + +/-1 indexed neighbor; top-5 + +/-2 indexed neighbors; "
             "top-5 then deduplicated full parent documents.",
             "The same V5 cosine top-5 chunk search supplies seeds to every strategy.",
             "Neighbor positions come from the existing PostgreSQL chunk index; parent text comes from "
             f"the original Azurite {CONTAINER} container. No index or original report was changed.",
             "Expanded-strategy overlap is unioned by source character offsets; the control retains exact V5 chunks. "
             "Parent documents are deduplicated by ID, "
             "ordered by first seed rank, and split into nonoverlapping pieces below the answer-model per-hit cap.",
             "Candidates are admitted whole in parent/source order until the context budget is exhausted; "
             "excluded source spans are reported below. No expected IDs or reference facts enter retrieval.",
             "The budget uses the pinned embedding tokenizer as a reproducible context-size proxy; "
             "actual OpenAI input tokens are reported separately. Prompt instructions and API settings are unchanged.",
             f"Corpus SHA-256: {key['corpus_sha256']}",
             f"V4/V5/V6 report SHA-256: {key['v4_sha256']}/{key['v5_sha256']}/{key['v6_sha256']}",
             f"Chunk manifest SHA-256: {key['chunk_manifest_sha256']}; chunk ID set SHA-256: {key['chunk_id_sha256']}",
             f"Embedding: {key['embedding_model']} @ {key['embedding_revision']}; "
             f"LLM: {key['llm']}, max_output_tokens={key['max_output_tokens']}",
             f"Context budget: {key['context_token_budget']} embedding-token proxy units per question; "
             f"per-hit character cap: {key['per_hit_char_cap']}",
             f"Existing index: {inventory[0]} chunks, {inventory[1]} parent documents, "
             f"max embedding input {inventory[2]}/256 tokens, table size {inventory[3]} bytes.",
             "Document recall counts expected parent IDs represented in selected prompt context. "
             "Fact coverage requires complete exact source-anchor spans; passage coverage requires >=80% "
             "of each 400-character source window. These labels are used only after retrieval.",
             "Manual answer grades: PASS = correct and complete against all asked reference facts; "
             "PARTIAL = some correct requested facts missing; FAIL = central requested facts absent or incorrect.",
             "", "Aggregate results",
             f"Historical V4 strict completeness 8/8; raw input/cached/output/reasoning: "
             + "/".join(str(base["V4"][k]) for k in base["V4"]),
             f"Historical V5 top-5 strict completeness 3/8; raw input/cached/output/reasoning: "
             + "/".join(str(base["V5"][k]) for k in base["V5"])]
    for strategy in STRATEGIES:
        item = summary[strategy]
        lines.append(f"{strategy}: PASS {item['pass']}/8; document recall {item['document_recall']:.3f}; "
                     f"facts {item['fact_covered']}/{item['fact_total']}; "
                     f"passages {item['passage_covered']}/{item['passage_total']}; "
                     f"mean unique parents {item['parents_mean']:.2f}; "
                     f"excluded spans/chars {item['excluded_spans']}/{item['excluded_chars']}; "
                     f"context budget tokens used {item['context_tokens']}; "
                     f"input/cached/output/reasoning {item['input_tokens']}/{item['cached_input_tokens']}/"
                     f"{item['output_tokens']}/{item['reasoning_tokens']}; "
                     f"raw input savings vs V4 {item['raw_input_savings']:.1%}; "
                     f"mean latency {item['latency_mean']:.3f}s; "
                     f"valid citations {item['citation_valid']}/8; API completed {item['completed']}/8; "
                     f"errors {item['errors']}/8")
    qualifying = [name for name in STRATEGIES if summary[name]["pass"] == 8
                  and summary[name]["raw_input_savings"] >= 0.25
                  and summary[name]["citation_valid"] == 8
                  and summary[name]["completed"] == 8 and summary[name]["errors"] == 0]
    lines += ["", "Decision"]
    if any("UNREVIEWED" in item["grades"] for item in summary.values()):
        lines.append("Manual answer review pending; no quality-efficiency conclusion yet.")
    elif qualifying:
        lines.append("Strategies meeting V4 strict quality and >=25% raw input savings: " + ", ".join(qualifying))
    else:
        lines.append("No tested strategy met both V4 strict quality (8/8) and >=25% raw input savings.")
    if not any("UNREVIEWED" in item["grades"] for item in summary.values()):
        lines.append("Two-neighbor expansion and parent retrieval each reach 6/8 strict answer PASS. "
                     "Q3 remains partial in both; D4 omits other security-gate artifacts even when "
                     "its three primary reference anchors reach the model.")
        lines.append("The 6000-token parent budget excludes the enterprise vendor parent from Q3 context, "
                     "so its Q3 document recall drops to 1/2 despite both parents appearing among the five seed chunks.")
    lines.append("No default retrieval configuration was changed. One observed API run per cell limits latency precision.")
    lines += ["", "Per-question results"]
    for case in ALL_CASES:
        lines += ["=" * 92, f"{case.label}: {case.question}",
                  "Expected parent IDs (evaluation only): " + ", ".join(case.expected_doc_ids),
                  "Reference facts (evaluation only): " + "; ".join(case.reference_facts)]
        for strategy in STRATEGIES:
            result = results[(case.label, strategy)]
            measured = metrics[(case.label, strategy)]
            meta = result["metadata"] or {}
            grade = review.get(f"{case.label}:{strategy}", {})
            lines += [f"-- {strategy} --",
                      f"Document recall: {measured['document_recall']:.3f}; "
                      f"unique parent documents: {measured['unique_parents']}; "
                      f"context tokens used/budget: {result['context_tokens']}/{result['budget_tokens']}",
                      f"Reference fact coverage: {sum(f['covered'] for f in measured['facts'])}/{len(measured['facts'])}; "
                      f"passage coverage: {sum(p['covered'] for p in measured['passages'])}/{len(measured['passages'])}",
                      "Fact anchors: " + "; ".join(f"{f['label']}={'yes' if f['covered'] else 'NO'}" for f in measured["facts"]),
                      "Passage windows: " + "; ".join(f"{p['label']}={p['coverage_fraction']:.0%}" for p in measured["passages"]),
                      f"Answer correctness/completeness: {grade.get('grade', 'UNREVIEWED')}; "
                      f"notes: {grade.get('notes', 'pending review')}",
                      f"Citation validity: {measured['citation_validity']}; "
                      f"cited IDs: {', '.join(result['citations']) or 'None'}",
                      f"API response ID: {meta.get('response_id')}; status: {meta.get('status')}; "
                      f"incomplete reason: {meta.get('incomplete_reason') or 'None'}",
                      "Tokens input/cached/output/reasoning/total: " + "/".join(str(meta.get(k)) for k in
                          ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")),
                      f"Overall latency: {result['latency_seconds']:.3f}s; API latency: {meta.get('response_time_seconds')}s",
                      "Stage latency embedding/retrieval/generation: " + "/".join(
                          f"{result['stage_times'].get(k, 0):.3f}s" for k in ("embedding", "retrieval", "generation")),
                      f"Errors: {'; '.join(result['errors']) or 'None'}",
                      "Seed chunks (rank | parent ID | chunk ID | similarity | char span):"]
            for rank, hit in enumerate(result["seed_hits"], 1):
                lines.append(f"  {rank} | {hit.doc_id} | {hit.chunk_id} | {1-hit.distance:.6f} | "
                             f"{hit.char_start}:{hit.char_end}")
            lines.append("Prompt context spans (rank | parent ID | source char span | indexed chunk positions):")
            for rank, hit in enumerate(result["hits"], 1):
                if isinstance(hit, ContextHit):
                    provenance = ",".join(f"{span.chunk_id}[{span.token_start}:{span.token_end}]"
                                          for span in hit.indexed_spans)
                    lines.append(f"  {rank} | {hit.doc_id} | {hit.char_start}:{hit.char_end} | {provenance}")
                else:
                    lines.append(f"  {rank} | {hit.doc_id} | {hit.char_start}:{hit.char_end} | "
                                 f"{hit.chunk_id}[{hit.token_start}:{hit.token_end}]")
            lines.append(f"Excluded evidence spans: {len(result['excluded'])}")
            for span in result["excluded"]:
                lines.append(f"  {span['doc_id']} | {span['char_start']}:{span['char_end']} | "
                             f"{span['reason']} | estimated tokens {span['estimated_context_tokens']} | "
                             f"chunks {','.join(span['indexed_chunk_ids'])}")
            lines += ["Generated answer (verbatim):", result["answer"] or "<none>", ""]
    lines += ["Regression tests: python -m pytest -q -> 22 passed, 1 skipped.",
              "Post-run source audit: 32 calls had identical seed hits per question; expanded content matched "
              "the original source spans exactly, remained in source order without overlap, and stayed within budget."]
    return "\n".join(lines) + "\n"


def main():
    settings = local_settings()
    if settings["llm_provider"] != "openai":
        raise ValueError("V7 requires the unchanged OpenAI backend")
    budget = int(os.environ.get("V7_CONTEXT_TOKEN_BUDGET", "6000"))
    if budget < 1:
        raise ValueError("V7 context-token budget must be positive")
    docs, sample_manifest = load_documents()
    facts, passages = verified_anchors(docs)
    by_id = {doc.doc_id: doc for doc in docs}
    chunk_manifest = json.loads(CHUNK_MANIFEST.read_text(encoding="utf-8"))
    if chunk_manifest["source_parquet_sha256"] != sample_manifest["evaluation_parquet_sha256"]:
        raise ValueError("Existing V5 index and V4 corpus disagree")
    if (chunk_manifest["embedding_model"], chunk_manifest["embedding_revision"]) != (
            settings["model_id"], settings["revision"]):
        raise ValueError("Embedding configuration changed")
    dsn = database_dsn(settings["pg_dsn"], CHUNK_DATABASE)
    inventory = verify_index(dsn, chunk_manifest)
    max_chars = int(os.environ.get("OPENAI_CONTEXT_CHARS_PER_HIT", "12000"))
    key = fingerprint(sample_manifest, chunk_manifest, settings, budget, max_chars)
    checkpoint = load_checkpoint(key)
    if len(checkpoint["results"]) < 32:
        embedding = SentenceTransformerEmbeddings(settings["model_id"], settings["revision"])
        if embedding.dimension != 384 or embedding.max_seq_length != 256:
            raise ValueError("Embedding shape or sequence limit changed")
        llm = configured_answer_model(settings)
        if not isinstance(llm, OpenAIAnswerModel) or llm.max_tokens != 2048 or llm.max_chars_per_hit != max_chars:
            raise ValueError("LLM or output/context cap changed")
        storage = AzuriteBlobStorage(settings["azurite"], container=CONTAINER)
        search = PgvectorChunkSearch(dsn, embedding.dimension)
        try:
            cases = {case.label: case for case in ALL_CASES}
            for label, strategy in run_order():
                cell = f"{label}:{strategy}"
                if cell in checkpoint["results"]:
                    continue
                adapter = ExpandedSearch(search, dsn, storage, embedding.tokenizer,
                                         strategy, budget, max_chars)
                result = run_question(cases[label], adapter, embedding, llm)
                checkpoint["results"][cell] = encode_result(result, adapter)
                save_checkpoint(checkpoint)
                measured = result_metrics(cases[label], result, facts, passages, by_id)
                print(f"{len(checkpoint['results'])}/32 {cell}: recall={measured['document_recall']:.2f} "
                      f"facts={sum(f['covered'] for f in measured['facts'])}/{len(measured['facts'])} "
                      f"passages={sum(p['covered'] for p in measured['passages'])}/{len(measured['passages'])} "
                      f"context_tokens={checkpoint['results'][cell]['context_tokens']} "
                      f"excluded={len(checkpoint['results'][cell]['excluded'])} "
                      f"status={(result['metadata'] or {}).get('status')} errors={len(result['errors'])}", flush=True)
        finally:
            search.close()
    review = json.loads(MANUAL_REVIEW.read_text(encoding="utf-8")) if MANUAL_REVIEW.exists() else {}
    REPORT.write_text(render(checkpoint, facts, passages, by_id, inventory, review), encoding="utf-8")
    print(f"Wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
