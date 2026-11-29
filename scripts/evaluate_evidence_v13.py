"""EAR-7 V13 matched evaluation: dev -> freeze -> untouched eval -> render.

The checkpoint saves each actual API run. Expected IDs and source anchors are
used only in report scoring, never by the retrieval or answer pipeline.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from openai import OpenAI

from enterprise_rag.adaptive import AdaptiveRAG, EvidenceAwareAgenticRAG
from enterprise_rag.adaptive import query_signature
from enterprise_rag.agentic import AgentLimits, BalancedRetrievalTools, BoundedAgenticRAG
from enterprise_rag.evidence_driven import EvidenceDrivenRAG
from enterprise_rag.providers import (
    AzuriteBlobStorage, EVIDENCE_COMPLETE_INSTRUCTIONS, OpenAIAnswerModel,
    SentenceTransformerEmbeddings, local_settings,
)
from scripts.evaluate_agentic_v11 import (
    PRICING_SOURCE, cost_usd, evidence_metrics, file_hash,
    retrieve_baseline_context, run_baseline,
)
from scripts.evaluate_adaptive_v12 import load_json, save_json
from scripts.evaluate_chunks_v5 import CHUNK_DATABASE, load_documents
from scripts.evaluate_coverage import CONTAINER, database_dsn
from scripts.v13_sets import ANCHORS, DEVELOPMENT, EVALUATION, verify_v13_sets


WORK = ROOT / "data/derived/evidence_evaluation_v13"
CHECKPOINT = WORK / "checkpoint.json"
FREEZE = WORK / "frozen_config.json"
REVIEW = WORK / "manual_review.json"
TEST = WORK / "test_result.json"
REPORT = ROOT / "rag_test_results_v13.txt"
MODES = ("v10_vector", "conventional_hybrid", "v11_agentic",
         "v12_deterministic", "v13_evidence_hybrid")
LIMITS = AgentLimits()


def identity(settings: dict, manifest: dict) -> dict:
    return {"corpus_sha256": manifest["evaluation_parquet_sha256"],
            "v10_report_sha256": file_hash(ROOT / "rag_test_results_v10.txt"),
            "v11_report_sha256": file_hash(ROOT / "rag_test_results_v11.txt"),
            "v12_report_sha256": file_hash(ROOT / "rag_test_results_v12.txt"),
            "sets_sha256": file_hash(ROOT / "scripts/v13_sets.py"),
            "implementation_sha256": file_hash(ROOT / "src/enterprise_rag/evidence_driven.py"),
            "agentic_sha256": file_hash(ROOT / "src/enterprise_rag/agentic.py"),
            "adaptive_sha256": file_hash(ROOT / "src/enterprise_rag/adaptive.py"),
            "providers_sha256": file_hash(ROOT / "src/enterprise_rag/providers.py"),
            "model": settings["openai_model"], "embedding_model": settings["model_id"],
            "embedding_revision": settings["revision"], "limits": asdict(LIMITS),
            "dev_questions": [(c.label, c.question) for c in DEVELOPMENT],
            "eval_questions": [(c.label, c.question) for c in EVALUATION]}


def normalized_uncached_cost(calls: list[dict]) -> float:
    return sum(((call.get("input_tokens") or 0) * .10 +
                (call.get("output_tokens") or 0) * .50) / 1_000_000
               for call in calls)


def make_anchors(documents) -> dict:
    by_id = {doc.doc_id: doc for doc in documents}
    result = {}
    for case in DEVELOPMENT + EVALUATION:
        result[case.label] = []
        for doc_id, label in ANCHORS[case.label]:
            start = by_id[doc_id].content.index(label)
            result[case.label].append({"doc_id": doc_id, "label": label,
                                       "start": start, "end": start + len(label)})
    return result


def audit_v13(results: dict, documents) -> dict:
    by_id = {doc.doc_id: doc for doc in documents}
    maxima = {"llm_calls": 0, "tool_calls": 0, "retrieval_rounds": 0,
              "context_tokens": 0, "output_tokens": 0, "latency_seconds": 0.0}
    for case in DEVELOPMENT + EVALUATION:
        row = results.get(f"{case.label}:v13_evidence_hybrid")
        if row is None:
            continue
        values = {"llm_calls": len(row["model_calls"]),
                  "tool_calls": row["tool_calls"],
                  "retrieval_rounds": row["retrieval_rounds"],
                  "context_tokens": row["context_tokens"] or 0,
                  "output_tokens": sum(call.get("output_tokens") or 0
                                       for call in row["model_calls"]),
                  "latency_seconds": row["latency_seconds"]}
        for name, value in values.items():
            maxima[name] = max(maxima[name], value)
        for hit in row["context_hits"]:
            source = by_id[hit["doc_id"]].content
            if hit["content"] != source[hit["char_start"]:hit["char_end"]]:
                raise ValueError(f"V13 {case.label} context differs from indexed source")
        queries = [case.question] + [event["query"] for event in row["trajectory"]
                                     if event.get("node") == "retrieve_tool" and "query" in event]
        if len({query_signature(query) for query in queries}) != len(queries):
            raise ValueError(f"V13 {case.label} repeated an equivalent retrieval query")
    if (maxima["llm_calls"] > LIMITS.max_llm_calls or
        maxima["tool_calls"] > LIMITS.max_tool_calls or
        maxima["retrieval_rounds"] > LIMITS.max_additional_retrieval_iterations + 1 or
        maxima["context_tokens"] > LIMITS.max_context_tokens or
        maxima["output_tokens"] > LIMITS.max_total_output_tokens or
        maxima["latency_seconds"] > LIMITS.max_execution_seconds):
        raise ValueError(f"V13 exceeded configured execution limits: {maxima}")
    return maxima


def run_phase(phase: str) -> None:
    settings = local_settings()
    documents, manifest = load_documents()
    verify_v13_sets(documents)
    key = json.loads(json.dumps(identity(settings, manifest)))
    checkpoint = load_json(CHECKPOINT, {"identity": key, "results": {}})
    if checkpoint["identity"] != key:
        raise ValueError("V13 checkpoint identity changed; preserve the old experiment")
    if phase == "eval":
        if load_json(FREEZE, {}) != key:
            raise ValueError("Freeze V13 code, data, models, and limits before untouched evaluation")
        if any(f"{case.label}:{mode}" not in checkpoint["results"]
               for case in DEVELOPMENT for mode in MODES):
            raise ValueError("Complete V13 development measurements first")
    elif FREEZE.exists() and load_json(FREEZE, {}) != key:
        raise ValueError("Frozen V13 configuration changed")
    embedding = SentenceTransformerEmbeddings(settings["model_id"], settings["revision"])
    tools = BalancedRetrievalTools(
        database_dsn(settings["pg_dsn"], CHUNK_DATABASE), embedding,
        AzuriteBlobStorage(settings["azurite"], container=CONTAINER))
    client = OpenAI(timeout=60, max_retries=0)
    conventional = OpenAIAnswerModel(settings["openai_model"], max_tokens=2048,
                                     client=client, instructions=EVIDENCE_COMPLETE_INSTRUCTIONS)
    v11 = BoundedAgenticRAG(tools, client, settings["openai_model"], LIMITS)
    v12 = AdaptiveRAG(tools, conventional,
                      EvidenceAwareAgenticRAG(tools, client, settings["openai_model"], LIMITS),
                      client, settings["openai_model"])
    v13 = EvidenceDrivenRAG(tools, conventional, client, settings["openai_model"],
                            LIMITS, fast_path="hybrid")
    cases = DEVELOPMENT if phase == "dev" else EVALUATION
    try:
        for case in cases:
            for mode in MODES:
                cell = f"{case.label}:{mode}"
                if cell in checkpoint["results"]:
                    continue
                started = perf_counter()
                if mode in {"v10_vector", "conventional_hybrid"}:
                    retrieval = "vector" if mode == "v10_vector" else "hybrid"
                    context = retrieve_baseline_context(case.question, retrieval, tools)
                    row = run_baseline(case.question, context, conventional)
                    row["latency_seconds"] = perf_counter() - started
                    row["retrieval_strategy"] = retrieval
                    row["escalated"] = False
                elif mode == "v11_agentic":
                    row = v11.run(case.question, "hybrid")
                    row["latency_seconds"] = perf_counter() - started
                    row["retrieval_strategy"] = "hybrid_agentic"
                    row["escalated"] = True
                elif mode == "v12_deterministic":
                    row = v12.run(case.question, "deterministic")
                    row["retrieval_strategy"] = "adaptive_vector_or_hybrid"
                    row["escalated"] = row["route"] == "agentic"
                else:
                    row = v13.run(case.question)
                    row["retrieval_strategy"] = "hybrid_then_seeded_agent"
                row["latency_kind"] = "fresh_observed_end_to_end"
                checkpoint["results"][cell] = row
                save_json(CHECKPOINT, checkpoint)
                print(f"{len(checkpoint['results'])}/{len(MODES)*(len(DEVELOPMENT)+len(EVALUATION))} "
                      f"{cell}: {row['status']} escalated={row['escalated']} "
                      f"calls={len(row['model_calls'])} "
                      f"cached=${cost_usd(row['model_calls']):.6f}", flush=True)
    finally:
        tools.close()
    render()


def freeze() -> None:
    if FREEZE.exists():
        raise ValueError("V13 configuration already frozen")
    settings = local_settings()
    documents, manifest = load_documents()
    verify_v13_sets(documents)
    checkpoint = load_json(CHECKPOINT, {"results": {}})
    if any(f"{case.label}:{mode}" not in checkpoint["results"]
           for case in DEVELOPMENT for mode in MODES):
        raise ValueError("Complete development measurements before freezing")
    save_json(FREEZE, identity(settings, manifest))
    print(f"Frozen V13 configuration: {FREEZE}")


def render() -> None:
    settings = local_settings()
    documents, manifest = load_documents()
    verify_v13_sets(documents)
    key = json.loads(json.dumps(identity(settings, manifest)))
    checkpoint = load_json(CHECKPOINT, {"results": {}})
    review = load_json(REVIEW, {})
    by_id = {doc.doc_id: doc for doc in documents}
    anchors = make_anchors(documents)
    maxima = audit_v13(checkpoint["results"], documents)
    lines = ["EAR-7 V13 evidence-driven adaptive RAG evaluation",
             f"Rendered: {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "Development uses the prior E7/T1 regression cases plus a BlueHarbor numeric "
             "evidence gap. The untouched evaluation uses eight new source documents and "
             "two corpus-absent identifiers. No expected ID, anchor, or answer enters runtime.",
             "All five modes are fresh, matched end-to-end calls on the unchanged 212-document "
             "chunk index. V13 assesses required evidence before generation, then reuses "
             "the first hybrid retrieval when escalating to bounded LangGraph.",
             f"V10/V11/V12 report SHA-256: {key['v10_report_sha256']}/"
             f"{key['v11_report_sha256']}/{key['v12_report_sha256']}",
             f"Corpus SHA-256: {key['corpus_sha256']}; set SHA-256: {key['sets_sha256']}",
             f"V13 implementation SHA-256: {key['implementation_sha256']}",
             f"Frozen before eval: {FREEZE.exists()}; frozen configuration matches: "
             f"{load_json(FREEZE, {}) == key}",
             "Costs use GPT-6 Luna standard text rates (" + PRICING_SOURCE +
             "). Observed cost discounts cached input; normalized uncached cost "
             "prices all input at the uncached rate. Local embeddings, storage, "
             "infrastructure, cache-write premiums, and taxes are excluded.",
             "One run per cell does not establish variance. Correctness and completeness "
             "were manually reviewed against frozen sources; evidence recall uses source "
             "anchors. No default, previous implementation, index, or earlier report changed.",
             "V13 source, query-uniqueness, and execution-bound audit: " +
             json.dumps(maxima, sort_keys=True) + "; all checks passed.", ""]
    for phase, cases in (("development", DEVELOPMENT), ("untouched_evaluation", EVALUATION)):
        lines.append(f"Aggregate: {phase} ({len(cases)} questions)")
        answerable = [case for case in cases if case.expected_doc_ids]
        unanswerable = [case for case in cases if not case.expected_doc_ids]
        for mode in MODES:
            rows = [checkpoint["results"].get(f"{case.label}:{mode}") for case in cases]
            if any(row is None for row in rows):
                lines.append(f"  {mode}: pending {sum(row is None for row in rows)} cells")
                continue
            grades = [review.get(f"{case.label}:{mode}", {}) for case in cases]
            calls = [call for row in rows for call in row["model_calls"]]
            measures = [evidence_metrics(case, checkpoint["results"][f"{case.label}:{mode}"],
                                         anchors, by_id) for case in answerable]
            recall = sum(item["document_recall"] for item in measures) / len(measures)
            covered = sum(sum(anchor["covered"] for anchor in item["facts"]) for item in measures)
            total = sum(len(item["facts"]) for item in measures)
            abstained = sum(review.get(f"{case.label}:{mode}", {}).get("completeness") == "COMPLETE"
                            for case in unanswerable)
            incorrect_partials = sum(row["status"] == "partial" and
                                     grade.get("completeness") == "COMPLETE"
                                     for row, grade in zip(rows, grades))
            lines.append(f"  {mode}: correct {sum(g.get('correctness') == 'CORRECT' for g in grades)}/{len(cases)}, "
                         f"complete {sum(g.get('completeness') == 'COMPLETE' for g in grades)}/{len(cases)}, "
                         f"unreviewed {sum(not g for g in grades)}; doc recall {recall:.3f}, "
                         f"evidence {covered}/{total}; safe unanswerable responses "
                         f"{abstained}/{len(unanswerable)}; citations valid "
                         f"{sum(row['citation_validity'] in ('valid','not_applicable') for row in rows)}/{len(cases)}; "
                         f"incorrect partial classifications {incorrect_partials}; "
                         f"escalations {sum(row['escalated'] for row in rows)}, "
                         f"LLM calls {len(calls)}, tool calls {sum(row['tool_calls'] for row in rows)}, "
                         f"mean latency {sum(row['latency_seconds'] for row in rows)/len(rows):.3f}s; "
                         f"observed cached cost ${cost_usd(calls):.5f}, "
                         f"normalized uncached cost ${normalized_uncached_cost(calls):.5f}")
        lines.append("")
    if all(f"{case.label}:{mode}" in checkpoint["results"]
           for case in EVALUATION for mode in MODES):
        agent_calls = [call for case in EVALUATION
                       for call in checkpoint["results"][f"{case.label}:v11_agentic"]["model_calls"]]
        v13_calls = [call for case in EVALUATION
                     for call in checkpoint["results"][f"{case.label}:v13_evidence_hybrid"]["model_calls"]]
        lines += ["Untouched evaluation cost reduction versus V11:",
                  f"  observed cached: {(1-cost_usd(v13_calls)/cost_usd(agent_calls))*100:.1f}%",
                  f"  normalized uncached: "
                  f"{(1-normalized_uncached_cost(v13_calls)/normalized_uncached_cost(agent_calls))*100:.1f}%",
                  ""]
        if all(review.get(f"{case.label}:{mode}") for case in EVALUATION for mode in MODES):
            observed_reduction = 1-cost_usd(v13_calls)/cost_usd(agent_calls)
            normalized_reduction = 1-normalized_uncached_cost(v13_calls)/normalized_uncached_cost(agent_calls)
            lines += ["Observed findings",
                      "E7 regression: vector top five omitted the Orchid Tech source. "
                      "Hybrid ranked it fourth, included the p95 passage, and answered "
                      "correctly without an agent. V13 did the same after its evidence check.",
                      "The untouched eight source-backed cases had full document and anchor "
                      "recall with every retrieval mode. V13 did not add retrieval coverage "
                      "on this holdout.",
                      "J7 was an unnecessary V13 escalation: hybrid already had the playbook, "
                      "but the evidence assessor said its paths were missing. The final "
                      "answer covered the requested facts while the agent labeled it partial.",
                      "V13 explicitly abstained on both corpus-absent identifiers without "
                      "fabricated source citations. The other four modes also avoided "
                      "inventing those facts in these runs.",
                      f"The 40% cost-saving target was "
                      f"{'met' if observed_reduction >= .4 and normalized_reduction >= .4 else 'missed'}: "
                      f"observed cached savings {observed_reduction*100:.1f}%, "
                      f"normalized uncached savings {normalized_reduction*100:.1f}%. "
                      "Repeated evidence assessment and unnecessary escalation added cost.",
                      "No default configuration is changed. One run per cell and this small "
                      "question mix limit conclusions about broader quality and cost.", ""]
    lines.append("Per-question results")
    for phase, cases in (("development", DEVELOPMENT), ("evaluation", EVALUATION)):
        for case in cases:
            lines += ["="*90, f"{phase} {case.label}: {case.question}",
                      "Expected source IDs (scoring only): " + ", ".join(case.expected_doc_ids),
                      "Reference facts (scoring only): " + "; ".join(case.reference_facts)]
            for mode in MODES:
                row = checkpoint["results"].get(f"{case.label}:{mode}")
                if row is None:
                    continue
                grade = review.get(f"{case.label}:{mode}", {})
                if case.expected_doc_ids:
                    measure = evidence_metrics(case, row, anchors, by_id)
                    coverage = (f"doc recall {measure['document_recall']:.3f}, anchors " +
                                str([(item['label'], item['covered']) for item in measure['facts']]))
                else:
                    coverage = "unanswerable probe: no expected document or source anchor"
                lines += [f"-- {mode} --",
                          f"Grade: {grade.get('correctness','UNREVIEWED')}/"
                          f"{grade.get('completeness','UNREVIEWED')}; "
                          f"notes: {grade.get('notes','')}",
                          f"Status/termination: {row['status']}/{row['termination_reason']}; "
                          f"structured answer status: {row.get('answer_status', 'not_applicable')}; "
                          f"initial evidence: {row.get('initial_evidence_status', 'not_applicable')}; "
                          f"escalated: {row['escalated']}",
                          f"Retrieval: {row['retrieval_strategy']}; "
                          f"parents: {list(dict.fromkeys(hit['doc_id'] for hit in row['context_hits']))}; "
                          f"{coverage}",
                          f"Citations: {row['citation_validity']} {row['cited_ids']}; "
                          f"errors: {row['errors']}",
                          f"Rounds/tools/LLM calls: {row['retrieval_rounds']}/"
                          f"{row['tool_calls']}/{len(row['model_calls'])}; "
                          f"context tokens {row['context_tokens']}; excluded {len(row['excluded'])}",
                          f"API usage/metadata: {json.dumps(row['model_calls'], ensure_ascii=False)}",
                          f"Observed cached/normalized uncached cost: "
                          f"${cost_usd(row['model_calls']):.6f}/"
                          f"${normalized_uncached_cost(row['model_calls']):.6f}; "
                          f"latency {row['latency_seconds']:.3f}s",
                          f"Trajectory: {json.dumps(row['trajectory'], ensure_ascii=False)}",
                          "Generated answer (verbatim):", row["answer"], ""]
    if TEST.exists():
        test = load_json(TEST, {})
        lines.append(f"Regression tests: {test['command']} -> {test['outcome']}.")
    else:
        lines.append("Regression tests: pending final run.")
    REPORT.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("dev", "freeze", "eval", "render"))
    phase = parser.parse_args().phase
    if phase in {"dev", "eval"}:
        run_phase(phase)
    elif phase == "freeze":
        freeze()
    else:
        render()
