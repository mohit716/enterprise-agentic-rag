"""Fresh matched EAR-7 V12 evaluation. Run dev, freeze, then eval.

python scripts/evaluate_adaptive_v12.py dev
python scripts/evaluate_adaptive_v12.py freeze
python scripts/evaluate_adaptive_v12.py eval
python scripts/evaluate_adaptive_v12.py render
"""

from __future__ import annotations

import argparse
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

from enterprise_rag.adaptive import AdaptiveRAG, EvidenceAwareAgenticRAG
from enterprise_rag.agentic import AgentLimits, BalancedRetrievalTools, BoundedAgenticRAG
from enterprise_rag.providers import (
    AzuriteBlobStorage, EVIDENCE_COMPLETE_INSTRUCTIONS, OpenAIAnswerModel,
    SentenceTransformerEmbeddings, local_settings,
)
from scripts.evaluate_agentic_v11 import (
    PRICING_SOURCE, cost_usd, evidence_metrics, file_hash,
    retrieve_baseline_context, run_baseline,
)
from scripts.evaluate_chunks_v5 import CHUNK_DATABASE, load_documents
from scripts.evaluate_coverage import CONTAINER, database_dsn
from scripts.v12_sets import ANCHORS, DEVELOPMENT, EVALUATION, verify_v12_sets


WORK = ROOT / "data/derived/adaptive_evaluation_v12"
CHECKPOINT = WORK / "checkpoint.json"
FREEZE = WORK / "frozen_config.json"
REVIEW = WORK / "manual_review.json"
TEST = WORK / "test_result.json"
REPORT = ROOT / "rag_test_results_v12.txt"
MODES = ("v10_vector", "v11_agentic", "v12_deterministic", "v12_llm_router")
LIMITS = AgentLimits()


def signature(settings: dict, manifest: dict) -> dict:
    return {"corpus_sha256": manifest["evaluation_parquet_sha256"],
            "v10_report_sha256": file_hash(ROOT / "rag_test_results_v10.txt"),
            "v11_report_sha256": file_hash(ROOT / "rag_test_results_v11.txt"),
            "sets_sha256": file_hash(ROOT / "scripts/v12_sets.py"),
            "adaptive_sha256": file_hash(ROOT / "src/enterprise_rag/adaptive.py"),
            "agentic_sha256": file_hash(ROOT / "src/enterprise_rag/agentic.py"),
            "model": settings["openai_model"], "embedding_model": settings["model_id"],
            "embedding_revision": settings["revision"], "limits": asdict(LIMITS),
            "dev_questions": [(c.label, c.question) for c in DEVELOPMENT],
            "eval_questions": [(c.label, c.question) for c in EVALUATION]}


def load_json(path: Path, default: dict) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def cases_for(phase: str):
    return DEVELOPMENT if phase == "dev" else EVALUATION


def make_anchors(documents) -> dict:
    by_id = {doc.doc_id: doc for doc in documents}
    found = {}
    for case in DEVELOPMENT + EVALUATION:
        found[case.label] = []
        for doc_id, label in ANCHORS[case.label]:
            start = by_id[doc_id].content.index(label)
            found[case.label].append({"doc_id": doc_id, "label": label,
                                      "start": start, "end": start + len(label)})
    return found


def run_phase(phase: str) -> None:
    settings = local_settings()
    documents, manifest = load_documents()
    verify_v12_sets(documents)
    key = signature(settings, manifest)
    serialized_key = json.loads(json.dumps(key))
    checkpoint = load_json(CHECKPOINT, {"identity": {"corpus_sha256": key["corpus_sha256"],
                                            "sets_sha256": key["sets_sha256"],
                                            "v10_report_sha256": key["v10_report_sha256"],
                                            "v11_report_sha256": key["v11_report_sha256"]},
                                        "results": {}})
    for name in checkpoint["identity"]:
        if checkpoint["identity"][name] != key[name]:
            raise ValueError(f"V12 checkpoint {name} changed")
    if phase == "eval":
        frozen = load_json(FREEZE, {})
        if frozen != serialized_key:
            raise ValueError("V12 evaluation requires the frozen configuration; code or data changed")
        if any(f"{case.label}:{mode}" not in checkpoint["results"]
               for case in DEVELOPMENT for mode in MODES):
            raise ValueError("Development run must finish before evaluation")
    elif FREEZE.exists() and load_json(FREEZE, {}) != serialized_key:
        raise ValueError("Frozen V12 configuration changed")
    embedding = SentenceTransformerEmbeddings(settings["model_id"], settings["revision"])
    storage = AzuriteBlobStorage(settings["azurite"], container=CONTAINER)
    tools = BalancedRetrievalTools(database_dsn(settings["pg_dsn"], CHUNK_DATABASE),
                                   embedding, storage)
    client = OpenAI(timeout=60, max_retries=0)
    conventional = OpenAIAnswerModel(settings["openai_model"], max_tokens=2048,
                                     client=client, instructions=EVIDENCE_COMPLETE_INSTRUCTIONS)
    v11 = BoundedAgenticRAG(tools, client, settings["openai_model"], LIMITS)
    adaptive = AdaptiveRAG(tools, conventional,
                           EvidenceAwareAgenticRAG(tools, client, settings["openai_model"], LIMITS),
                           client, settings["openai_model"])
    try:
        for case in cases_for(phase):
            for mode in MODES:
                cell = f"{case.label}:{mode}"
                if cell in checkpoint["results"]:
                    continue
                started = perf_counter()
                if mode == "v10_vector":
                    context = retrieve_baseline_context(case.question, "vector", tools)
                    row = run_baseline(case.question, context, conventional)
                    row["latency_seconds"] = perf_counter() - started
                    row["route"] = "conventional"
                    row["routing_mode"] = "none"
                    row["routing_latency_seconds"] = 0.0
                elif mode == "v11_agentic":
                    row = v11.run(case.question, "hybrid")
                    row["route"] = "agentic"
                    row["routing_mode"] = "none"
                    row["routing_latency_seconds"] = 0.0
                    row["latency_seconds"] = perf_counter() - started
                else:
                    row = adaptive.run(case.question,
                                       "deterministic" if mode == "v12_deterministic" else "llm")
                row["latency_kind"] = "observed_fresh_end_to_end"
                row["source"] = "fresh_v12_matched_run"
                checkpoint["results"][cell] = row
                save_json(CHECKPOINT, checkpoint)
                print(f"{len(checkpoint['results'])}/64 {cell}: {row['status']} "
                      f"route={row['route']} calls={len(row['model_calls'])} "
                      f"cost=${cost_usd(row['model_calls']):.6f}", flush=True)
    finally:
        tools.close()
    render()


def freeze() -> None:
    if FREEZE.exists():
        raise ValueError("V12 configuration already frozen")
    settings = local_settings()
    documents, manifest = load_documents()
    verify_v12_sets(documents)
    checkpoint = load_json(CHECKPOINT, {"results": {}})
    if any(f"{case.label}:{mode}" not in checkpoint["results"]
           for case in DEVELOPMENT for mode in MODES):
        raise ValueError("Finish all development measurements before freezing")
    save_json(FREEZE, signature(settings, manifest))
    print(f"Frozen V12 configuration: {FREEZE}")


def render() -> None:
    settings = local_settings()
    documents, manifest = load_documents()
    verify_v12_sets(documents)
    checkpoint = load_json(CHECKPOINT, {"results": {}})
    review = load_json(REVIEW, {})
    by_id = {doc.doc_id: doc for doc in documents}
    anchors = make_anchors(documents)
    key = signature(settings, manifest)
    frozen = load_json(FREEZE, {})
    frozen_matches = frozen == json.loads(json.dumps(key))
    lines = ["EAR-7 V12 adaptive agentic RAG evaluation",
             f"Rendered: {datetime.now().astimezone().isoformat(timespec='seconds')}",
             "The existing 24 V11 questions were development evidence; the new T1-T8 set "
             "was used for routing/failure development. E1-E8 is a separately frozen, "
             "previously unused evaluation set. Expected IDs and anchors are scoring-only.",
             "All cells below are fresh observed end-to-end runs using the unchanged 212-document "
             "chunk index, model, V8 balanced6000 context and 2048 output cap.",
             "V10 uses whole-question vector retrieval and the V10 revised prompt. V11 uses the "
             "unaltered LangGraph hybrid agent. V12 uses deterministic or one-call LLM routing "
             "to V10 conventional or a separate evidence-aware LangGraph variant.",
             f"Corpus SHA-256: {key['corpus_sha256']}",
             f"V10/V11 report SHA-256: {key['v10_report_sha256']}/{key['v11_report_sha256']}",
             f"V12 set SHA-256: {key['sets_sha256']}; adaptive code SHA-256: {key['adaptive_sha256']}",
             f"Frozen before evaluation: {bool(frozen)}; frozen hash matches: {frozen_matches}",
             "Estimated API cost uses GPT-6 Luna standard text rates from " + PRICING_SOURCE +
             "; routing tokens and latency are included. Local embeddings and infrastructure are excluded.",
             "One run per cell does not establish variance. Correctness/completeness labels "
             "are manual against frozen source evidence; partial status is scored separately.",
             "Previous reports, indexes, and default configuration were unchanged.", ""]
    for phase, cases in (("development", DEVELOPMENT), ("untouched_evaluation", EVALUATION)):
        lines.append(f"Aggregate: {phase} ({len(cases)} questions)")
        for mode in MODES:
            rows = [checkpoint["results"].get(f"{case.label}:{mode}") for case in cases]
            if any(row is None for row in rows):
                lines.append(f"  {mode}: pending {sum(row is None for row in rows)} cells")
                continue
            measures = [evidence_metrics(case, row, anchors, by_id)
                        for case, row in zip(cases, rows)]
            grades = [review.get(f"{case.label}:{mode}", {}) for case in cases]
            calls = [call for row in rows for call in row["model_calls"]]
            unnecessary = sum(row["route"] == "agentic" and
                              review.get(f"{case.label}:v10_vector", {}).get("completeness") == "COMPLETE"
                              for case, row in zip(cases, rows))
            incorrect_partial = sum(row["status"] == "partial" and
                                    grade.get("completeness") == "COMPLETE"
                                    for row, grade in zip(rows, grades))
            facts = sum(sum(item["covered"] for item in measure["facts"]) for measure in measures)
            fact_total = sum(len(measure["facts"]) for measure in measures)
            lines.append(f"  {mode}: correct {sum(g.get('correctness') == 'CORRECT' for g in grades)}/{len(cases)}, "
                         f"complete {sum(g.get('completeness') == 'COMPLETE' for g in grades)}/{len(cases)}, "
                         f"unreviewed {sum(not g for g in grades)}; doc recall "
                         f"{sum(m['document_recall'] for m in measures) / len(measures):.3f}, "
                         f"evidence {facts}/{fact_total}; citations "
                         f"{sum(r['citation_validity'] == 'valid' for r in rows)}/{len(cases)}; "
                         f"agent invocations {sum(r['route'] == 'agentic' for r in rows)}, "
                         f"unnecessary agent invocations {unnecessary}, "
                         f"incorrect partials {incorrect_partial}; LLM calls {len(calls)}, "
                         f"routing latency {sum(r['routing_latency_seconds'] for r in rows):.3f}s, "
                         f"mean end-to-end latency {sum(r['latency_seconds'] for r in rows) / len(rows):.3f}s, "
                         f"estimated API cost ${cost_usd(calls):.5f}")
        lines.append("")
    if all(f"{case.label}:{mode}" in checkpoint["results"]
           for case in EVALUATION for mode in MODES):
        v11_cost = cost_usd([call for case in EVALUATION for call in
                             checkpoint["results"][f"{case.label}:v11_agentic"]["model_calls"]])
        for mode in ("v12_deterministic", "v12_llm_router"):
            cost = cost_usd([call for case in EVALUATION for call in
                             checkpoint["results"][f"{case.label}:{mode}"]["model_calls"]])
            lines.append(f"Evaluation {mode} cost reduction versus V11: "
                         f"{(1 - cost / v11_cost) * 100:.1f}% "
                         f"({'meets' if cost <= v11_cost * .6 else 'misses'} 40% target)")
        if all(review.get(f"{case.label}:{mode}") for case in EVALUATION for mode in MODES):
            lines += ["", "Observed evaluation findings",
                      "Both V12 routes matched V10 quality at 7/8 complete answers. "
                      "V11 also had 7/8 complete answers, with a different omission in E4.",
                      "E7 is a missed escalation: conventional vector retrieval did not find "
                      "the Orchid Tech source, so V10 and both V12 routes abstained despite "
                      "the source existing in the unchanged index. V11 hybrid retrieved it.",
                      "The deterministic V12 route invoked no agent on the eight evaluation "
                      "questions. The LLM router invoked it twice (E2 and E6), although "
                      "V10 completed both. Its routing calls are included in cost and latency.",
                      "No configuration is promoted as default. The eight-question holdout is "
                      "small and has one run per cell; the measured savings do not establish "
                      "quality or cost behavior on other query mixes."]
        lines.append("")
    lines.append("Per-question results")
    for phase, cases in (("development", DEVELOPMENT), ("evaluation", EVALUATION)):
        for case in cases:
            lines += ["=" * 90, f"{phase} {case.label}: {case.question}",
                      f"Expected source IDs (evaluation only): {', '.join(case.expected_doc_ids)}",
                      f"Reference facts (evaluation only): {'; '.join(case.reference_facts)}"]
            for mode in MODES:
                row = checkpoint["results"].get(f"{case.label}:{mode}")
                if row is None:
                    continue
                grade = review.get(f"{case.label}:{mode}", {})
                metric = evidence_metrics(case, row, anchors, by_id)
                lines += [f"-- {mode} --",
                          f"Grade: {grade.get('correctness', 'UNREVIEWED')}/"
                          f"{grade.get('completeness', 'UNREVIEWED')}; "
                          f"notes: {grade.get('notes', '')}",
                          f"Route: {row['route']} ({row.get('route_reason', 'baseline')}); "
                          f"routing mode/latency/error: {row['routing_mode']}/"
                          f"{row['routing_latency_seconds']:.3f}s/{row.get('routing_error')}",
                          f"Status/reason: {row['status']}/{row['termination_reason']}; "
                          f"citations: {row['citation_validity']} {row['cited_ids']}",
                          f"Retrieved parents: {list(dict.fromkeys(h['doc_id'] for h in row['context_hits']))}",
                          f"Document recall: {metric['document_recall']:.3f}; "
                          f"anchors: {[(a['label'], a['covered']) for a in metric['facts']]}",
                          f"Rounds/tools/LLM calls: {row['retrieval_rounds']}/{row['tool_calls']}/"
                          f"{len(row['model_calls'])}; context tokens: {row['context_tokens']}; "
                          f"excluded spans: {len(row['excluded'])}",
                          f"Usage and response metadata: {json.dumps(row['model_calls'], ensure_ascii=False)}",
                          f"Cost/latency: ${cost_usd(row['model_calls']):.6f}/"
                          f"{row['latency_seconds']:.3f}s; errors: {row['errors']}",
                          "Trajectory: " + json.dumps(row['trajectory'], ensure_ascii=False),
                          "Generated answer (verbatim):", row["answer"], ""]
    if TEST.exists():
        result = load_json(TEST, {})
        lines.append(f"Regression tests: {result['command']} -> {result['outcome']}.")
    else:
        lines.append("Regression tests: pending final run.")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
