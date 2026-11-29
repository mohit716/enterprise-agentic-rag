"""EAR-7 bounded LangGraph evaluation against frozen V8/V9/V10 baselines.

Run: python scripts/evaluate_agentic_v11.py
Existing 16 baseline answer calls are reused from the V10 checkpoint. The eight
previously unused questions get fresh four-way baseline calls, and all 24
questions get one live V11 agentic-hybrid run. Each new cell is checkpointed.
Evaluation labels never enter the agent or retrieval tools.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from openai import OpenAI

from enterprise_rag.agentic import AgentLimits, BalancedRetrievalTools, BoundedAgenticRAG
from enterprise_rag.providers import (
    AzuriteBlobStorage, BASE_ANSWER_INSTRUCTIONS, EVIDENCE_COMPLETE_INSTRUCTIONS,
    OpenAIAnswerModel, SearchHit, SentenceTransformerEmbeddings,
    answer_citations, local_settings,
)
from scripts.evaluate_balanced_v8 import D4_EXTRA
from scripts.evaluate_chunks_v5 import CHUNK_DATABASE, load_documents
from scripts.evaluate_coverage import CONTAINER, database_dsn
from scripts.evaluate_generation_v10 import (
    CHECKPOINT as V10_CHECKPOINT, REPORT as V10_REPORT,
)
from scripts.evaluate_hybrid_v9 import (
    CASES as PRIOR_CASES, CHECKPOINT as V9_CHECKPOINT,
    REPORT as V9_REPORT, anchor_sets,
)
from scripts.heldout_v11 import HELDOUT_CASES_V11, verify_heldout_v11


CASES = PRIOR_CASES + HELDOUT_CASES_V11
BASELINE_MODES = ("v8_vector", "v9_hybrid", "v10_vector_prompt", "v10_hybrid_prompt")
MODES = BASELINE_MODES + ("v11_agentic_hybrid",)
WORK_DIR = ROOT / "data/derived/agentic_evaluation_v11"
CHECKPOINT = WORK_DIR / "checkpoint.json"
REVIEW = WORK_DIR / "manual_review.json"
TEST_RESULT = WORK_DIR / "test_result.json"
REPORT = ROOT / "rag_test_results_v11.txt"
PRICING = {"input": 0.10, "cached_input": 0.01, "output": 0.50}
PRICING_SOURCE = "https://developers.openai.com/api/docs/models/gpt-6-luna"
LIMITS = AgentLimits()


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(v9: dict, v10: dict, corpus_manifest: dict, settings: dict) -> dict:
    return {"v9_report_sha256": file_hash(V9_REPORT),
            "v10_report_sha256": file_hash(V10_REPORT),
            "v9_checkpoint_sha256": file_hash(V9_CHECKPOINT),
            "v10_checkpoint_sha256": file_hash(V10_CHECKPOINT),
            "heldout_definition_sha256": file_hash(ROOT / "scripts/heldout_v11.py"),
            "corpus_sha256": corpus_manifest["evaluation_parquet_sha256"],
            "chunk_manifest_sha256": v9["fingerprint"]["chunk_manifest_sha256"],
            "model": settings["openai_model"],
            "embedding_model": settings["model_id"],
            "embedding_revision": settings["revision"],
            "limits": asdict(LIMITS), "pricing_per_million": PRICING,
            "questions": [(case.label, case.question) for case in CASES]}


def load_checkpoint(key: dict) -> dict:
    if not CHECKPOINT.exists():
        return {"fingerprint": key, "contexts": {}, "results": {}}
    saved = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    if saved["fingerprint"] != json.loads(json.dumps(key)):
        raise ValueError("Existing V11 checkpoint belongs to another experiment")
    return saved


def save_checkpoint(value: dict) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CHECKPOINT.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(CHECKPOINT)


def cost_usd(calls: list[dict]) -> float:
    total = 0.0
    for usage in calls:
        input_tokens = usage.get("input_tokens") or 0
        cached = min(usage.get("cached_input_tokens") or 0, input_tokens)
        output = usage.get("output_tokens") or 0
        total += ((input_tokens - cached) * PRICING["input"] +
                  cached * PRICING["cached_input"] + output * PRICING["output"]) / 1_000_000
    return total


def prior_baselines(v9: dict, v10: dict) -> dict:
    """Reuse earlier actual answers; compose retrieval and generation latencies."""
    converted = {}
    mapping = {
        "v8_vector": ("v8_vector", "original"),
        "v9_hybrid": ("hybrid_rrf", "original"),
        "v10_vector_prompt": ("v8_vector", "evidence_complete"),
        "v10_hybrid_prompt": ("hybrid_rrf", "evidence_complete"),
    }
    for case in PRIOR_CASES:
        for mode, (retrieval, prompt) in mapping.items():
            old = v10["results"][f"{case.label}:{retrieval}:{prompt}"]
            context = v9["results"][f"{case.label}:{retrieval}"]
            retrieval_seconds = sum(context["stage_times"].get(key, 0)
                                    for key in ("embedding", "retrieval"))
            converted[f"{case.label}:{mode}"] = {
                "answer": old["answer"], "cited_ids": old["citations"],
                "citation_validity": old["citation_validity"],
                "status": "complete" if (old["metadata"] or {}).get("status") == "completed"
                          and not old["errors"] else "failed",
                "termination_reason": (old["metadata"] or {}).get("incomplete_reason")
                                      or (old["errors"][0] if old["errors"] else "response_completed"),
                "errors": old["errors"], "model_calls": [old["metadata"]] if old["metadata"] else [],
                "retrieval_rounds": 1, "tool_calls": 1,
                "trajectory": [{"node": "reused_v9_retrieval", "retrieval_seconds": retrieval_seconds},
                               {"node": "reused_v10_generation", "latency_seconds": old["latency_seconds"]}],
                "context_hits": context["hits"], "seed_hits": context["seed_hits"],
                "excluded": context["excluded"], "allocations": context["allocations"],
                "context_tokens": context["context_tokens"],
                "latency_seconds": retrieval_seconds + old["latency_seconds"],
                "latency_kind": "composed_from_separate_v9_v10_calls",
                "source": "V10 checkpoint answer and V9 checkpoint context"}
    return converted


def retrieve_baseline_context(question: str, retrieval: str,
                              tools: BalancedRetrievalTools) -> dict:
    started = perf_counter()
    seeds, trace = tools.search(question, "vector" if retrieval == "vector" else "hybrid")
    if len(seeds) != 5:
        raise ValueError(f"Baseline retrieval returned {len(seeds)} seeds")
    selection = tools.assemble(seeds, LIMITS.max_context_tokens)
    return {"hits": [asdict(hit) for hit in selection.hits],
            "seeds": [asdict(hit) for hit in seeds], "trace": trace,
            "excluded": [asdict(span) for span in selection.excluded],
            "allocations": [asdict(item) for item in selection.allocations],
            "context_tokens": selection.context_tokens,
            "retrieval_seconds": perf_counter() - started}


def run_baseline(question: str, context: dict, model: OpenAIAnswerModel) -> dict:
    hits = [SearchHit(**{key: hit[key] for key in
                        ("doc_id", "chunk_id", "source_type", "title", "content", "distance")})
            for hit in context["hits"]]
    started = perf_counter()
    answer = ""
    errors = []
    try:
        answer = model.answer(question, hits)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        answer = getattr(exc, "partial_answer", "")
    metadata = asdict(model.last_generation) if model.last_generation else None
    try:
        citations = answer_citations(answer, hits)
        citation_validity = "valid"
    except ValueError as exc:
        citations = []
        citation_validity = f"invalid: {exc}"
        errors.append(str(exc))
    generation_seconds = perf_counter() - started
    return {"answer": answer, "cited_ids": citations,
            "citation_validity": citation_validity,
            "status": "complete" if metadata and metadata["status"] == "completed" and not errors else "failed",
            "termination_reason": (metadata or {}).get("incomplete_reason") or
                                  (errors[0] if errors else "response_completed"),
            "errors": errors, "model_calls": [metadata] if metadata else [],
            "retrieval_rounds": 1, "tool_calls": 1,
            "trajectory": [{"node": "retrieve", "trace": context["trace"],
                            "latency_seconds": context["retrieval_seconds"]},
                           {"node": "generate", "latency_seconds": generation_seconds}],
            "context_hits": context["hits"], "seed_hits": context["seeds"],
            "excluded": context["excluded"], "allocations": context["allocations"],
            "context_tokens": context["context_tokens"],
            "latency_seconds": context["retrieval_seconds"] + generation_seconds,
            "latency_kind": "observed_retrieval_plus_generation",
            "source": "fresh_V11_heldout_baseline"}


def evidence_metrics(case, row: dict, anchors: dict, by_id: dict) -> dict:
    intervals = [(hit["doc_id"], hit["char_start"], hit["char_end"])
                 for hit in row.get("context_hits", [])]
    parents = {doc_id for doc_id, _, _ in intervals}

    def covered(doc_id, start, end):
        slices = sorted((max(start, left), min(end, right))
                        for name, left, right in intervals
                        if name == doc_id and left < end and right > start)
        cursor = start
        count = 0
        for left, right in slices:
            if right > cursor:
                count += right - max(cursor, left)
                cursor = right
        return count

    items = []
    passages = []
    for anchor in anchors[case.label]:
        fact = covered(anchor["doc_id"], anchor["start"], anchor["end"])
        items.append({"label": anchor["label"], "doc_id": anchor["doc_id"],
                      "covered": fact == anchor["end"] - anchor["start"]})
        end = min(len(by_id[anchor["doc_id"]].content), anchor["start"] + 400)
        fraction = covered(anchor["doc_id"], anchor["start"], end) / (end - anchor["start"])
        passages.append({"label": anchor["label"], "fraction": fraction,
                         "covered": fraction >= 0.8})
    return {"document_recall": len(parents & set(case.expected_doc_ids)) / len(case.expected_doc_ids),
            "facts": items, "passages": passages, "unique_parents": len(parents)}


def all_anchors(documents):
    prior, _ = anchor_sets(documents)
    new = verify_heldout_v11(documents)
    by_id = {doc.doc_id: doc for doc in documents}
    d4_id = next(case.expected_doc_ids[0] for case in PRIOR_CASES if case.label == "D4")
    supplemental = []
    for label in D4_EXTRA:
        start = by_id[d4_id].content.find(label)
        if start < 0:
            raise ValueError(f"Missing frozen D4 supplemental source: {label}")
        supplemental.append({"doc_id": d4_id, "label": label,
                             "start": start, "end": start + len(label)})
    prior["D4"] = prior["D4"] + supplemental
    return {**prior, **new}


def bootstrap_review() -> dict:
    prior_path = ROOT / "data/derived/generation_evaluation_v10/manual_review.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    mapping = {
        "v8_vector": ("v8_vector", "original"),
        "v9_hybrid": ("hybrid_rrf", "original"),
        "v10_vector_prompt": ("v8_vector", "evidence_complete"),
        "v10_hybrid_prompt": ("hybrid_rrf", "evidence_complete"),
    }
    review = {}
    for case in PRIOR_CASES:
        for mode, (retrieval, prompt) in mapping.items():
            review[f"{case.label}:{mode}"] = prior[f"{case.label}:{retrieval}:{prompt}"]
    return review


def summarize(cases, results, metrics, review):
    summary = {}
    for suite, subset in (("prior16", PRIOR_CASES), ("new8", HELDOUT_CASES_V11),
                          ("all24", CASES)):
        for mode in MODES:
            rows = [results[f"{case.label}:{mode}"] for case in subset]
            measures = [metrics[f"{case.label}:{mode}"] for case in subset]
            grades = [review.get(f"{case.label}:{mode}", {}) for case in subset]
            calls = [call for row in rows for call in row.get("model_calls", [])]
            summary[(suite, mode)] = {
                "correct": sum(g.get("correctness") == "CORRECT" for g in grades),
                "complete": sum(g.get("completeness") == "COMPLETE" for g in grades),
                "unreviewed": sum(not g for g in grades),
                "recall": sum(m["document_recall"] for m in measures) / len(measures),
                "facts": sum(sum(f["covered"] for f in m["facts"]) for m in measures),
                "fact_total": sum(len(m["facts"]) for m in measures),
                "passages": sum(sum(p["covered"] for p in m["passages"]) for m in measures),
                "passage_total": sum(len(m["passages"]) for m in measures),
                "valid_citations": sum(row["citation_validity"] == "valid" for row in rows),
                "complete_runs": sum(row["status"] == "complete" for row in rows),
                "errors": sum(bool(row["errors"]) for row in rows),
                "llm_calls": len(calls),
                "tool_calls": sum(row["tool_calls"] for row in rows),
                "retrieval_rounds": sum(row["retrieval_rounds"] for row in rows),
                "tokens": {name: sum((call or {}).get(name) or 0 for call in calls)
                           for name in ("input_tokens", "cached_input_tokens", "output_tokens",
                                        "reasoning_tokens")},
                "cost_usd": cost_usd(calls),
                "mean_latency": sum(row["latency_seconds"] for row in rows) / len(rows),
            }
    return summary


def verify_agent_bounds(results: dict, documents) -> dict:
    by_id = {doc.doc_id: doc for doc in documents}
    maxima = {"retrieval_rounds": 0, "tool_calls": 0, "llm_calls": 0,
              "context_tokens": 0, "output_tokens": 0, "latency_seconds": 0.0}
    for case in CASES:
        row = results[f"{case.label}:v11_agentic_hybrid"]
        output = sum(call.get("output_tokens") or 0 for call in row["model_calls"])
        values = {"retrieval_rounds": row["retrieval_rounds"],
                  "tool_calls": row["tool_calls"], "llm_calls": len(row["model_calls"]),
                  "context_tokens": row["context_tokens"] or 0,
                  "output_tokens": output, "latency_seconds": row["latency_seconds"]}
        for key, value in values.items():
            maxima[key] = max(maxima[key], value)
        for hit in row["context_hits"]:
            parent = by_id[hit["doc_id"]]
            if hit["content"] != parent.content[hit["char_start"]:hit["char_end"]]:
                raise ValueError(f"V11 context span differs from source for {case.label}")
    if (maxima["retrieval_rounds"] > LIMITS.max_additional_retrieval_iterations + 1 or
        maxima["tool_calls"] > LIMITS.max_tool_calls or
        maxima["llm_calls"] > LIMITS.max_llm_calls or
        maxima["context_tokens"] > LIMITS.max_context_tokens or
        maxima["output_tokens"] > LIMITS.max_total_output_tokens or
        maxima["latency_seconds"] > LIMITS.max_execution_seconds):
        raise ValueError(f"V11 run exceeded configured bounds: {maxima}")
    return maxima


def render(checkpoint: dict, documents, review: dict) -> str:
    expected = {f"{case.label}:{mode}" for case in CASES for mode in MODES}
    if set(checkpoint["results"]) != expected:
        raise ValueError(f"V11 report needs {len(expected)} results, found {len(checkpoint['results'])}")
    if any(f"{case.label}:{strategy}" not in checkpoint["contexts"]
           for case in HELDOUT_CASES_V11 for strategy in ("vector", "hybrid")):
        raise ValueError("New held-out baseline contexts are missing")
    by_id = {doc.doc_id: doc for doc in documents}
    maxima = verify_agent_bounds(checkpoint["results"], documents)
    anchors = all_anchors(documents)
    metrics = {f"{case.label}:{mode}": evidence_metrics(
        case, checkpoint["results"][f"{case.label}:{mode}"], anchors, by_id)
        for case in CASES for mode in MODES}
    summary = summarize(CASES, checkpoint["results"], metrics, review)
    key = checkpoint["fingerprint"]
    lines = ["EAR-7 RAG V11 bounded LangGraph agentic retrieval evaluation",
             f"Rendered: {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "V11 agent runs a LangGraph plan -> vector/hybrid tool retrieval -> V8 balanced6000 "
             "context -> evidence assessment -> at most two additional retrieval rounds -> "
             "answer -> evidence verification -> citation validation. Source aliases S1, S2, ... "
             "are mapped by parent rank to original document IDs before output.",
             "Comparators: V8 vector/original prompt; V9 hybrid/original prompt; V10 "
             "vector/revised prompt; V10 hybrid/revised prompt. The prior 16 comparator answers "
             "are reused from V10 with V9 contexts; the new eight comparator answers are fresh "
             "calls over the same index. V11 hybrid is run fresh for all 24 questions.",
             "Prior-comparator end-to-end latencies are composed from separate V9 retrieval and "
             "V10 generation calls. New-eight comparator and all V11 latencies are observed "
             "end-to-end. Do not treat composed and observed latency as matched measurements.",
             "The eight new questions use the first eligible, previously unused documents "
             "selected by SHA-256('EAR-7-heldout-v1:' + doc_id). Questions and source anchors "
             "were frozen in scripts/heldout_v11.py before V11 retrieval. Expected IDs and "
             "anchors are used only in post-run scoring, never in the graph.",
             f"Corpus SHA-256: {key['corpus_sha256']}; chunk manifest SHA-256: {key['chunk_manifest_sha256']}",
             f"V9/V10 report SHA-256: {key['v9_report_sha256']}/{key['v10_report_sha256']}",
             f"Held-out definition SHA-256: {key['heldout_definition_sha256']}",
             f"Model: {key['model']}; embedding: {key['embedding_model']} @ {key['embedding_revision']}",
             f"Limits: {json.dumps(key['limits'], sort_keys=True)}",
             "Estimated OpenAI standard text cost: uncached input $0.10, cached input $0.01, "
             f"output $0.50 per 1M tokens ({PRICING_SOURCE}). It excludes local embeddings, "
             "infrastructure, cache-write premiums, and taxes. Input tokens include cached input.",
             "Fact coverage requires the exact anchor in final prompt context; passage coverage "
             "requires at least 80% of its following 400-character source window. D4 also "
             "tracks the three security-gate artifacts omitted in V8/V9.",
             "Manual correctness means factual claims are supported, even in a labeled partial answer; "
             "completeness means all requested source-supported points are covered. Citation validity "
             "and agent termination are scored separately. "
             "One run per question/configuration does not measure generation variance.",
             "No default configuration, retrieval index, or prior report was changed.",
             "Post-run bound and provenance audit: " + json.dumps(maxima, sort_keys=True) +
             "; all V11 context spans matched the original source documents.",
             "", "Aggregate comparison"]
    for suite, subset in (("prior16", PRIOR_CASES), ("new8", HELDOUT_CASES_V11),
                          ("all24", CASES)):
        lines.append(f"{suite} ({len(subset)} questions):")
        for mode in MODES:
            item = summary[(suite, mode)]
            tokens = item["tokens"]
            lines.append(f"  {mode}: correct {item['correct']}/{len(subset)}, complete "
                         f"{item['complete']}/{len(subset)}, unreviewed {item['unreviewed']}; "
                         f"doc recall {item['recall']:.3f}, evidence {item['facts']}/{item['fact_total']} "
                         f"facts and {item['passages']}/{item['passage_total']} passages; "
                         f"citations valid {item['valid_citations']}/{len(subset)}, complete runs "
                         f"{item['complete_runs']}/{len(subset)}, errors {item['errors']}; "
                         f"retrieval rounds/tool calls/LLM calls "
                         f"{item['retrieval_rounds']}/{item['tool_calls']}/{item['llm_calls']}; "
                         f"input/cached/output/reasoning tokens "
                         f"{tokens['input_tokens']}/{tokens['cached_input_tokens']}/"
                         f"{tokens['output_tokens']}/{tokens['reasoning_tokens']}; "
                         f"estimated cost ${item['cost_usd']:.5f}; "
                         f"mean latency {item['mean_latency']:.3f}s")
    if any(summary[("all24", mode)]["unreviewed"] for mode in MODES):
        lines.append("Manual review pending for some new runs; quality counts are provisional.")
    else:
        agent = summary[("all24", "v11_agentic_hybrid")]
        baseline = summary[("all24", "v10_vector_prompt")]
        partials = [case.label for case in CASES if checkpoint["results"][
            f"{case.label}:v11_agentic_hybrid"]["status"] == "partial"]
        lines += ["", "Observed findings",
                  f"V11 completeness was {agent['complete']}/24 versus "
                  f"{baseline['complete']}/24 for V10 vector/revised prompt. Document recall "
                  f"and tracked source evidence were unchanged at {agent['recall']:.3f} "
                  f"and {agent['facts']}/{agent['fact_total']} facts. Extra retrieval did not "
                  "recover the separate Support automation source for N3.",
                  f"V11 citations validated in {agent['valid_citations']}/24 runs. It returned "
                  f"{agent['complete_runs']}/24 complete agent statuses and marked "
                  f"{len(partials)} partial: {', '.join(partials)}. Manual review found that "
                  "five of those partial statuses still contained complete answers to the "
                  "source-supported question; the sufficiency check was conservative.",
                  "D4 still omitted the network diagram, scoped access list, and KMS proof "
                  "despite all tracked source anchors appearing in final context. N3 remained "
                  "the genuine missing-evidence case across all strategies.",
                  f"V11 used {agent['llm_calls']} LLM calls, {agent['tool_calls']} retrieval tool calls, "
                  f"and {agent['retrieval_rounds']} retrieval rounds over 24 questions. "
                  f"Estimated API cost was ${agent['cost_usd']:.5f}, "
                  f"{agent['cost_usd'] / baseline['cost_usd']:.1f}x the V10 vector/revised "
                  "comparator. Mean observed V11 latency was "
                  f"{agent['mean_latency']:.3f}s; comparator latency includes composed "
                  "V9/V10 measurements for the prior 16 and is not a matched latency test.",
                  "The agentic configuration is not promoted as the default. The evaluation "
                  "supports improving evidence assessment and query reformulation on a fresh "
                  "development set before another held-out comparison."]
    lines += ["", "Per-question results"]
    for case in CASES:
        lines += ["=" * 92, f"{case.label}: {case.question}",
                  "Expected parent IDs (evaluation only): " + ", ".join(case.expected_doc_ids),
                  "Reference facts (evaluation only): " + "; ".join(case.reference_facts)]
        for mode in MODES:
            cell = f"{case.label}:{mode}"
            row = checkpoint["results"][cell]
            measure = metrics[cell]
            grade = review.get(cell, {})
            calls = row.get("model_calls", [])
            tokens = {name: sum((call or {}).get(name) or 0 for call in calls)
                      for name in ("input_tokens", "cached_input_tokens", "output_tokens",
                                   "reasoning_tokens")}
            parent_ids = list(dict.fromkeys(hit["doc_id"] for hit in row.get("context_hits", [])))
            lines += [f"-- {mode} --",
                      f"Quality correctness/completeness: {grade.get('correctness', 'UNREVIEWED')}/"
                      f"{grade.get('completeness', 'UNREVIEWED')}; notes: {grade.get('notes', 'pending review')}",
                      f"Status/termination: {row['status']}/{row['termination_reason']}; "
                      f"citation validity: {row['citation_validity']}",
                      f"Retrieved parent IDs: {', '.join(parent_ids) or 'None'}; "
                      f"cited IDs: {', '.join(row['cited_ids']) or 'None'}",
                      f"Document recall {measure['document_recall']:.3f}; "
                      f"facts {sum(x['covered'] for x in measure['facts'])}/{len(measure['facts'])}; "
                      f"passages {sum(x['covered'] for x in measure['passages'])}/{len(measure['passages'])}",
                      "Fact anchors: " + "; ".join(f"{x['label']}={'yes' if x['covered'] else 'NO'}"
                                                 for x in measure["facts"]),
                      f"Context proxy tokens {row['context_tokens']}; excluded spans {len(row['excluded'])}; "
                      f"retrieval rounds {row['retrieval_rounds']}; tool calls {row['tool_calls']}; "
                      f"LLM calls {len(calls)}",
                      f"Tokens input/cached/output/reasoning: {tokens['input_tokens']}/"
                      f"{tokens['cached_input_tokens']}/{tokens['output_tokens']}/"
                      f"{tokens['reasoning_tokens']}; estimated cost ${cost_usd(calls):.6f}",
                      f"Latency {row['latency_seconds']:.3f}s ({row.get('latency_kind','observed')}); "
                      f"errors: {'; '.join(row['errors']) or 'None'}"]
            if mode == "v11_agentic_hybrid":
                lines.append("Alias map: " + json.dumps(row.get("alias_map", {}), sort_keys=True))
                lines.append("Plan: " + json.dumps(row.get("plan", {}), ensure_ascii=False))
                lines.append("Evidence assessment: " + json.dumps(row.get("assessment", {}), ensure_ascii=False))
                lines.append("Answer verification: " + json.dumps(row.get("verification", {}), ensure_ascii=False))
            lines.append("LLM response metadata:")
            for call in calls:
                lines.append("  " + json.dumps(call, ensure_ascii=False, sort_keys=True))
            lines.append("Agent/retrieval trajectory:")
            for step in row.get("trajectory", []):
                lines.append("  " + json.dumps(step, ensure_ascii=False, sort_keys=True))
            lines += ["Generated answer (verbatim):", row["answer"] or "<none>", ""]
    if TEST_RESULT.exists():
        test = json.loads(TEST_RESULT.read_text(encoding="utf-8"))
        lines.append(f"Regression tests: {test['command']} -> {test['outcome']}.")
    else:
        lines.append("Regression tests: pending final run.")
    return "\n".join(lines) + "\n"


def main() -> None:
    settings = local_settings()
    if settings["llm_provider"] != "openai":
        raise ValueError("V11 requires the existing OpenAI answer model")
    v9 = json.loads(V9_CHECKPOINT.read_text(encoding="utf-8"))
    v10 = json.loads(V10_CHECKPOINT.read_text(encoding="utf-8"))
    documents, corpus_manifest = load_documents()
    verify_heldout_v11(documents)
    if corpus_manifest["evaluation_parquet_sha256"] != v9["fingerprint"]["corpus_sha256"]:
        raise ValueError("V11 corpus differs from V9")
    if settings["openai_model"] != v9["fingerprint"]["llm"]:
        raise ValueError("V11 LLM differs from prior evaluations")
    key = fingerprint(v9, v10, corpus_manifest, settings)
    checkpoint = load_checkpoint(key)
    for cell, row in prior_baselines(v9, v10).items():
        checkpoint["results"].setdefault(cell, row)
    save_checkpoint(checkpoint)
    embedding = SentenceTransformerEmbeddings(settings["model_id"], settings["revision"])
    if embedding.dimension != 384 or embedding.max_seq_length != 256:
        raise ValueError("Pinned embedding configuration changed")
    storage = AzuriteBlobStorage(settings["azurite"], container=CONTAINER)
    dsn = database_dsn(settings["pg_dsn"], CHUNK_DATABASE)
    tools = BalancedRetrievalTools(dsn, embedding, storage)
    client = OpenAI(timeout=60, max_retries=0)
    models = {
        "original": OpenAIAnswerModel(settings["openai_model"], max_tokens=2048,
                                      client=client, instructions=BASE_ANSWER_INSTRUCTIONS),
        "revised": OpenAIAnswerModel(settings["openai_model"], max_tokens=2048,
                                     client=client, instructions=EVIDENCE_COMPLETE_INSTRUCTIONS),
    }
    agent = BoundedAgenticRAG(tools, client, settings["openai_model"], LIMITS)
    try:
        for case in HELDOUT_CASES_V11:
            for strategy in ("vector", "hybrid"):
                context_key = f"{case.label}:{strategy}"
                if context_key not in checkpoint["contexts"]:
                    checkpoint["contexts"][context_key] = retrieve_baseline_context(
                        case.question, strategy, tools)
                    save_checkpoint(checkpoint)
            for mode, strategy, prompt in (
                ("v8_vector", "vector", "original"),
                ("v9_hybrid", "hybrid", "original"),
                ("v10_vector_prompt", "vector", "revised"),
                ("v10_hybrid_prompt", "hybrid", "revised"),
            ):
                cell = f"{case.label}:{mode}"
                if cell in checkpoint["results"]:
                    continue
                row = run_baseline(case.question,
                                   checkpoint["contexts"][f"{case.label}:{strategy}"],
                                   models[prompt])
                checkpoint["results"][cell] = row
                save_checkpoint(checkpoint)
                print(f"{len(checkpoint['results'])}/120 {cell}: {row['status']} "
                      f"citation={row['citation_validity']}", flush=True)
        for case in CASES:
            cell = f"{case.label}:v11_agentic_hybrid"
            if cell in checkpoint["results"]:
                continue
            row = agent.run(case.question, "hybrid")
            row["latency_kind"] = "observed_end_to_end"
            row["source"] = "fresh_V11_agentic_hybrid"
            checkpoint["results"][cell] = row
            save_checkpoint(checkpoint)
            print(f"{len(checkpoint['results'])}/120 {cell}: {row['status']} "
                  f"reason={row['termination_reason']} rounds={row['retrieval_rounds']} "
                  f"calls={len(row['model_calls'])} citation={row['citation_validity']}", flush=True)
    finally:
        tools.close()
    review = json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else bootstrap_review()
    if not REVIEW.exists():
        REVIEW.write_text(json.dumps(review, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    REPORT.write_text(render(checkpoint, documents, review), encoding="utf-8")
    print(f"Wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
