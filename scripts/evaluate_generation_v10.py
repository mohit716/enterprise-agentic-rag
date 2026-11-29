"""Paired V10 generation experiment over frozen V9 retrieval contexts.

Run: python scripts/evaluate_generation_v10.py
The 64 independent OpenAI calls are checkpointed after each response. Retrieval
hits come from the V9 checkpoint and are identical within each prompt pair.
Expected IDs and reference facts are used only for post-generation review.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from enterprise_rag.providers import (
    AnswerGenerationStatusError, BASE_ANSWER_INSTRUCTIONS,
    EVIDENCE_COMPLETE_INSTRUCTIONS, OpenAIAnswerModel, SearchHit,
    answer_citations, configured_answer_model, local_settings,
)
from scripts.evaluate_chunks_v5 import load_documents
from scripts.evaluate_hybrid_v9 import (
    CASES, MODES as V9_MODES, V8_REPORT, REPORT as V9_REPORT, CHECKPOINT as V9_CHECKPOINT,
    anchor_sets, evaluate_metrics, verify_saved_contexts,
)


MODES = ("v8_vector", "hybrid_rrf")
PROMPTS = ("original", "evidence_complete")
WORK_DIR = ROOT / "data/derived/generation_evaluation_v10"
CHECKPOINT = WORK_DIR / "checkpoint.json"
REVIEW = WORK_DIR / "manual_review.json"
TEST_RESULT = WORK_DIR / "test_result.json"
REPORT = ROOT / "rag_test_results_v10.txt"
HIT_FIELDS = ("doc_id", "chunk_id", "source_type", "title", "content", "distance")


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def context_sha256(hits: list[dict]) -> str:
    # This is the exact ordered evidence sent to the LLM before per-hit cap.
    payload = [{key: hit[key] for key in HIT_FIELDS} for hit in hits]
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def fingerprint(v9: dict, settings: dict, max_chars: int) -> dict:
    return {
        "v8_report_sha256": file_sha256(V8_REPORT),
        "v9_report_sha256": file_sha256(V9_REPORT),
        "v9_checkpoint_sha256": file_sha256(V9_CHECKPOINT),
        "v9_corpus_sha256": v9["fingerprint"]["corpus_sha256"],
        "model": settings["openai_model"],
        "max_output_tokens": 2048,
        "per_hit_char_cap": max_chars,
        "instructions": {
            "original": BASE_ANSWER_INSTRUCTIONS,
            "evidence_complete": EVIDENCE_COMPLETE_INSTRUCTIONS,
        },
        "contexts": {f"{case.label}:{mode}": context_sha256(v9["results"][f"{case.label}:{mode}"]["hits"])
                     for case in CASES for mode in MODES},
        "questions": [(case.label, case.question) for case in CASES],
    }


def load_checkpoint(key: dict) -> dict:
    if not CHECKPOINT.exists():
        return {"fingerprint": key, "results": {}}
    saved = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if saved["fingerprint"] != json.loads(json.dumps(key)):
        raise ValueError("Existing V10 checkpoint belongs to a different experiment")
    return saved


def save_checkpoint(data: dict) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    temp = CHECKPOINT.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(CHECKPOINT)


def run_order():
    for index, case in enumerate(CASES):
        for mode in (MODES if index % 2 == 0 else MODES[::-1]):
            for prompt in (PROMPTS if index % 2 == 0 else PROMPTS[::-1]):
                yield case, mode, prompt


def run_case(question: str, source_hits: list[dict], llm: OpenAIAnswerModel) -> dict:
    """Generate against frozen evidence without any evaluation labels or facts."""
    hits = [SearchHit(**{key: hit[key] for key in HIT_FIELDS}) for hit in source_hits]
    result = {"answer": "", "citations": [], "citation_validity": "not_checked",
              "errors": [], "metadata": None, "latency_seconds": None,
              "context_sha256": context_sha256(source_hits)}
    started = perf_counter()
    try:
        try:
            result["answer"] = llm.answer(question, hits)
        except AnswerGenerationStatusError as exc:
            result["answer"] = exc.partial_answer
            result["errors"].append(str(exc))
        finally:
            result["metadata"] = asdict(llm.last_generation) if llm.last_generation else None
        try:
            result["citations"] = answer_citations(result["answer"], hits)
            result["citation_validity"] = "valid"
        except ValueError as exc:
            result["citation_validity"] = f"invalid: {exc}"
            result["errors"].append(str(exc))
            result["citations"] = sorted(set(re.findall(r"\[([A-Za-z0-9_-]+)\]", result["answer"])))
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["latency_seconds"] = perf_counter() - started
    return result


def aggregate(cases, results, review):
    output = {}
    for suite, subset in (("original", CASES[:8]), ("heldout", CASES[8:]), ("all", CASES)):
        for mode in MODES:
            for prompt in PROMPTS:
                rows = [results[f"{case.label}:{mode}:{prompt}"] for case in subset]
                grades = [review.get(f"{case.label}:{mode}:{prompt}", {}) for case in subset]
                output[(suite, mode, prompt)] = {
                    "correct": sum(g.get("correctness") == "CORRECT" for g in grades),
                    "complete": sum(g.get("completeness") == "COMPLETE" for g in grades),
                    "valid": sum(r["citation_validity"] == "valid" for r in rows),
                    "completed": sum((r["metadata"] or {}).get("status") == "completed" for r in rows),
                    "errors": sum(bool(r["errors"]) for r in rows),
                    "tokens": {key: sum((r["metadata"] or {}).get(key) or 0 for r in rows)
                               for key in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")},
                    "latency": sum(r["latency_seconds"] for r in rows) / len(rows),
                }
    return output


def render(checkpoint: dict, v9: dict, documents, review: dict) -> str:
    expected = {f"{case.label}:{mode}:{prompt}" for case in CASES for mode in MODES for prompt in PROMPTS}
    if set(checkpoint["results"]) != expected:
        raise ValueError("V10 report requires all 64 paired generation calls")
    results = checkpoint["results"]
    by_id = {doc.doc_id: doc for doc in documents}
    facts, passages = anchor_sets(documents)
    v9_results = {(case.label, mode): v9["results"][f"{case.label}:{mode}"]
                  for case in CASES for mode in MODES}
    verify_saved_contexts({(case.label, mode): v9["results"][f"{case.label}:{mode}"]
                           for case in CASES for mode in V9_MODES}, documents)
    key = checkpoint["fingerprint"]
    for case in CASES:
        for mode in MODES:
            source = v9_results[(case.label, mode)]
            expected_hash = context_sha256(source["hits"])
            for prompt in PROMPTS:
                if results[f"{case.label}:{mode}:{prompt}"]["context_sha256"] != expected_hash:
                    raise ValueError(f"Prompt pair has different evidence for {case.label}:{mode}")
    metrics = {(case.label, mode): evaluate_metrics(case, v9_results[(case.label, mode)],
                                                   mode, facts, passages, by_id,
                                                   key["per_hit_char_cap"])
               for case in CASES for mode in MODES}
    summary = aggregate(CASES, results, review)
    lines = ["RAG V10 answer-generation and citation-validation reliability evaluation",
             f"Rendered: {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "64 independent OpenAI calls: 16 frozen questions x V8 vector and V9 hybrid retrieval "
             "x original and evidence-completeness prompts. Each prompt pair receives identical ordered "
             "V9 retrieved hits, titles, source text, and per-hit character cap; no retrieval is rerun.",
             "Original instructions are byte-for-byte the V9 OpenAI instructions. Revised instructions "
             "only add a generic evidence-completeness check; neither expected IDs nor reference facts "
             "enter runtime generation. Model, 2048 output cap, and 12000-character per-hit cap are unchanged.",
             "Citation validation now ignores ordinary Go slice brackets, Markdown code and links while "
             "rejecting malformed and unknown document citations. Both prompt variants use this same validator.",
             f"V8 report SHA-256: {key['v8_report_sha256']}; V9 report SHA-256: {key['v9_report_sha256']}",
             f"V9 checkpoint SHA-256: {key['v9_checkpoint_sha256']}; corpus SHA-256: {key['v9_corpus_sha256']}",
             f"Model: {key['model']}; output cap: {key['max_output_tokens']}; "
             f"per-hit character cap: {key['per_hit_char_cap']}",
             "Quality grades are manual against frozen source evidence after generation. Correctness counts "
             "completed, usable responses whose claims are supported; completeness means they cover all requested "
             "requirements and relevant source conditions. One run per cell does not measure variance.",
             "No default prompt or retrieval configuration is changed.",
             "", "Aggregate comparison"]
    for suite, subset in (("original", CASES[:8]), ("heldout", CASES[8:]), ("all", CASES)):
        lines.append(f"{suite} ({len(subset)} questions):")
        for mode in MODES:
            for prompt in PROMPTS:
                item = summary[(suite, mode, prompt)]
                tokens = item["tokens"]
                lines.append(f"  {mode}/{prompt}: correct {item['correct']}/{len(subset)}, "
                             f"complete {item['complete']}/{len(subset)}, citations valid "
                             f"{item['valid']}/{len(subset)}, API completed {item['completed']}/{len(subset)}, "
                             f"errors {item['errors']}/{len(subset)}, input/cached/output/reasoning "
                             f"{tokens['input_tokens']}/{tokens['cached_input_tokens']}/"
                             f"{tokens['output_tokens']}/{tokens['reasoning_tokens']}, "
                             f"mean latency {item['latency']:.3f}s")
    if len(review) != 64:
        lines.append("Manual answer review pending; aggregate quality counts are provisional.")
    else:
        lines += ["", "Observed findings",
                  "The revised prompt completed D4's network diagram, scoped access list, and KMS proof "
                  "for both retrieval strategies. For H3, it added the authzMapper KMS key ARN condition "
                  "with hybrid retrieval but the V8 vector answer still omitted it.",
                  "Hybrid Q3 with the revised prompt ended at the unchanged 2048-token cap. The API status "
                  "was incomplete, the answer stopped mid-sentence, and it also contained a shortened "
                  "document citation ID. It is counted as "
                  "an error rather than a successful answer. The other 63 responses completed.",
                  "All four H5 answers include Go slice syntax and valid source citations; the revised "
                  "citation validator no longer rejects the ordinary [] brackets."]
        for mode in MODES:
            before = summary[("all", mode, "original")]
            after = summary[("all", mode, "evidence_complete")]
            lines.append(f"{mode}: completeness {before['complete']}/16 -> {after['complete']}/16; "
                         f"input tokens {before['tokens']['input_tokens']} -> {after['tokens']['input_tokens']} "
                         f"({after['tokens']['input_tokens'] / before['tokens']['input_tokens'] - 1:+.1%}); "
                         f"output tokens {before['tokens']['output_tokens']} -> {after['tokens']['output_tokens']} "
                         f"({after['tokens']['output_tokens'] / before['tokens']['output_tokens'] - 1:+.1%}); "
                         f"mean latency {before['latency']:.3f}s -> {after['latency']:.3f}s.")
        lines.append("Cached-input counts vary strongly with call order and provider caching; raw input "
                     "token counts include cached input. This single-run, 16-question comparison does "
                     "not justify changing the default prompt or retrieval configuration.")
    lines += ["", "Per-question paired results"]
    for case in CASES:
        lines += ["=" * 92, f"{case.label}: {case.question}",
                  "Reference facts (evaluation only): " + "; ".join(case.reference_facts)]
        for mode in MODES:
            source = v9_results[(case.label, mode)]
            metric = metrics[(case.label, mode)]
            lines += [f"-- {mode}: frozen retrieval context --",
                      f"Context SHA-256: {context_sha256(source['hits'])}; "
                      f"source spans: {len(source['hits'])}; proxy tokens: {source['context_tokens']}",
                      f"Retrieved parent IDs: {', '.join(dict.fromkeys(hit['doc_id'] for hit in source['hits']))}",
                      f"Document recall: {metric['document_recall']:.3f}; "
                      f"fact coverage: {sum(x['covered'] for x in metric['facts'])}/{len(metric['facts'])}; "
                      f"passage coverage: {sum(x['covered'] for x in metric['passages'])}/{len(metric['passages'])}"]
            for prompt in PROMPTS:
                row = results[f"{case.label}:{mode}:{prompt}"]
                meta = row["metadata"] or {}
                grade = review.get(f"{case.label}:{mode}:{prompt}", {})
                lines += [f"  {prompt} prompt:",
                          f"  Correctness/completeness: {grade.get('correctness', 'UNREVIEWED')}/"
                          f"{grade.get('completeness', 'UNREVIEWED')}; notes: {grade.get('notes', 'pending review')}",
                          f"  Citations: {row['citation_validity']}; cited IDs: {', '.join(row['citations']) or 'None'}",
                          f"  Response ID/status/incomplete reason: {meta.get('response_id')}/"
                          f"{meta.get('status')}/{meta.get('incomplete_reason') or 'None'}",
                          "  Tokens input/cached/output/reasoning/total: " + "/".join(str(meta.get(k)) for k in
                              ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")),
                          f"  Latency overall/API: {row['latency_seconds']:.3f}s/"
                          f"{meta.get('response_time_seconds')}s; errors: {'; '.join(row['errors']) or 'None'}",
                          "  Generated answer (verbatim):", row["answer"] or "<none>", ""]
    if TEST_RESULT.exists():
        test = json.loads(TEST_RESULT.read_text(encoding="utf-8"))
        lines.append(f"Regression tests: {test['command']} -> {test['outcome']}.")
    else:
        lines.append("Regression tests: pending final run.")
    return "\n".join(lines) + "\n"


def main() -> None:
    settings = local_settings()
    if settings["llm_provider"] != "openai":
        raise ValueError("V10 requires the unchanged OpenAI answer provider")
    v9 = json.loads(V9_CHECKPOINT.read_text(encoding="utf-8"))
    documents, sample_manifest = load_documents()
    if v9["fingerprint"]["corpus_sha256"] != sample_manifest["evaluation_parquet_sha256"]:
        raise ValueError("V9 contexts do not match the frozen evaluation corpus")
    max_chars = v9["fingerprint"]["per_hit_char_cap"]
    if settings["openai_model"] != v9["fingerprint"]["llm"]:
        raise ValueError("LLM changed from V9")
    key = fingerprint(v9, settings, max_chars)
    checkpoint = load_checkpoint(key)
    if len(checkpoint["results"]) < 64:
        baseline = configured_answer_model(settings)
        if not isinstance(baseline, OpenAIAnswerModel) or baseline.max_tokens != 2048 or baseline.max_chars_per_hit != max_chars:
            raise ValueError("Answer model or output/context cap changed")
        revised = OpenAIAnswerModel(baseline.model, baseline.timeout, baseline.max_tokens,
                                    baseline.max_chars_per_hit,
                                    instructions=EVIDENCE_COMPLETE_INSTRUCTIONS)
        for case, mode, prompt in run_order():
            cell = f"{case.label}:{mode}:{prompt}"
            if cell in checkpoint["results"]:
                continue
            hits = v9["results"][f"{case.label}:{mode}"]["hits"]
            llm = baseline if prompt == "original" else revised
            result = run_case(case.question, hits, llm)
            checkpoint["results"][cell] = result
            save_checkpoint(checkpoint)
            print(f"{len(checkpoint['results'])}/64 {cell}: "
                  f"status={(result['metadata'] or {}).get('status')} "
                  f"citation={result['citation_validity']} errors={len(result['errors'])}", flush=True)
    review = json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else {}
    REPORT.write_text(render(checkpoint, v9, documents, review), encoding="utf-8")
    print(f"Wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
