"""Opt-in V13 hybrid fast path with structured evidence-gated escalation.

Assessment receives the question and retrieved passages only. It never sees
evaluation labels. The seeded agent starts with the same retrieval batch and
context, so an escalation does not repeat the first search or embedding call.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
from time import perf_counter
from typing import Literal, Sequence

from .adaptive import EvidenceAwareAgenticRAG
from .agentic import (AgentLimits, AgentState, BalancedRetrievalTools, _event,
                      alias_hits, resolve_alias_citations)
from .chunk_search import ChunkSearchHit
from .balanced_context import BalancedSelection
from .providers import OpenAIAnswerModel


EvidenceStatus = Literal["sufficient", "partial", "insufficient_evidence", "error"]
FastPath = Literal["vector", "hybrid"]


@dataclass(frozen=True)
class EvidenceAssessment:
    status: EvidenceStatus
    requirements: tuple[str, ...]
    supported: tuple[str, ...]
    missing: tuple[str, ...]
    follow_up_query: str
    reason: str
    metadata: dict | None


def _assessment_from_json(value: dict, metadata: dict | None = None) -> EvidenceAssessment:
    parts = value.get("requirements")
    if not isinstance(parts, list) or not parts or len(parts) > 8:
        return EvidenceAssessment("error", (), (), (), "", "invalid_assessment_schema", metadata)
    required, supported, missing = [], [], []
    for part in parts:
        if not isinstance(part, dict) or not isinstance(part.get("name"), str) or not part["name"].strip() or not isinstance(part.get("supported"), bool):
            return EvidenceAssessment("error", (), (), (), "", "invalid_assessment_schema", metadata)
        name = " ".join(part["name"].split())[:180]
        required.append(name)
        (supported if part["supported"] else missing).append(name)
    query = value.get("follow_up_query", "")
    if not isinstance(query, str):
        query = ""
    status: EvidenceStatus = ("sufficient" if not missing else
                              "partial" if supported else "insufficient_evidence")
    return EvidenceAssessment(status, tuple(required), tuple(supported),
                              tuple(missing), " ".join(query.split())[:400],
                              "required_evidence_check", metadata)


def _response_metadata(response, purpose: str, elapsed: float) -> dict:
    usage = response.usage
    input_details = getattr(usage, "input_tokens_details", None)
    output_details = getattr(usage, "output_tokens_details", None)
    incomplete = getattr(response, "incomplete_details", None)
    return {"purpose": purpose, "response_id": response.id,
            "status": response.status,
            "incomplete_reason": getattr(incomplete, "reason", None),
            "input_tokens": getattr(usage, "input_tokens", None),
            "cached_input_tokens": getattr(input_details, "cached_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "reasoning_tokens": getattr(output_details, "reasoning_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
            "latency_seconds": elapsed}


def _first_json_object(text: str) -> dict:
    """Accept a first complete JSON object even if a model appends prose."""
    start = text.find("{")
    if start < 0:
        raise ValueError("Assessment did not contain JSON")
    value, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(value, dict):
        raise ValueError("Assessment JSON was not an object")
    return value


def _assessment_passages(question: str, selection: BalancedSelection) -> str:
    """Put mechanically relevant source lines first, then full source context."""
    hits, _ = alias_hits(selection)
    tokens = set(re.findall(r"[a-z0-9]+", question.casefold())) - {
        "what", "which", "when", "where", "does", "did", "for", "the", "and",
        "its", "are", "was", "how", "from", "with", "set", "about", "under",
    }
    candidates = []
    for hit in hits:
        for line in hit.content.splitlines():
            line = line.strip()
            if not 15 <= len(line) <= 500:
                continue
            words = set(re.findall(r"[a-z0-9]+", line.casefold()))
            score = len(tokens & words)
            if score:
                candidates.append((score, hit.doc_id, line))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    focused = []
    seen = set()
    for _, alias, line in candidates:
        if (alias, line) in seen:
            continue
        focused.append(f"[{alias}] {line}")
        seen.add((alias, line))
        if len(focused) == 12:
            break
    passages = "\n\n".join(f"[{hit.doc_id}] {hit.title}\n{hit.content}" for hit in hits)
    return ("Focused source lines (verify against full passages):\n" +
            "\n".join(focused) + "\n\nFull passages:\n" + passages)


ASSESS_INSTRUCTIONS = (
    "Check whether the supplied passages support every part explicitly asked in the "
    "question. Return only JSON with requirements as a list of objects having name "
    "(short requested fact) and supported (boolean), and follow_up_query (one "
    "source-search query for missing required evidence, or empty). Treat optional "
    "background as optional. Mark supported only when the passages contain enough "
    "evidence to answer that part; do not infer missing values or treat a related "
    "document as proof. For an unanswerable question, mark every part unsupported. "
    "Read the focused lines first, then verify against full passages. "
    "Do not answer the question."
)


def assess_evidence(question: str, selection: BalancedSelection, client, model: str,
                    *, timeout_seconds: float = 30) -> EvidenceAssessment:
    passages = _assessment_passages(question, selection)
    started = perf_counter()
    try:
        response = client.responses.create(
            model=model, instructions=ASSESS_INSTRUCTIONS,
            input=f"Question: {question}\nPassages:\n{passages}",
            reasoning={"effort": "none"}, max_output_tokens=360,
            store=False, timeout=timeout_seconds)
        metadata = _response_metadata(response, "fast_path_evidence_check",
                                      perf_counter() - started)
        if response.status != "completed":
            return EvidenceAssessment("error", (), (), (), "",
                                      f"response_{response.status}:{metadata['incomplete_reason']}", metadata)
        return _assessment_from_json(_first_json_object(response.output_text or ""), metadata)
    except Exception as exc:
        return EvidenceAssessment("error", (), (), (), "",
                                  f"{type(exc).__name__}: {exc}", None)


class SeededEvidenceAgent(EvidenceAwareAgenticRAG):
    """Continue the V12 graph from a frozen first retrieval and its assessment."""

    def _analyze(self, state: AgentState) -> dict:
        assessment = state["assessment"]
        plan = {"requirements": list(assessment["requirements"]),
                "subqueries": [state["question"]], "analysis_error": None}
        return {"plan": plan, "pending_queries": [],
                "trajectory": _event(state, "analyze", seeded=True,
                                      requirements=plan["requirements"])}

    def _retrieve(self, state: AgentState) -> dict:
        if state.get("retrieval_rounds", 0) == 0:
            selection = state["selection"]
            return {"retrieval_rounds": 1,
                    "trajectory": _event(state, "retrieve", seeded=True,
                                          context_tokens=selection.context_tokens,
                                          seed_parents=list(dict.fromkeys(
                                              hit.doc_id for hit in state["seed_hits"])))}
        return super()._retrieve(state)

    def _assess(self, state: AgentState) -> dict:
        if state["retrieval_rounds"] == 1:
            result = state["assessment"]
            return {"assessment": result,
                    "trajectory": _event(state, "assess", seeded=True, **result)}
        selection = state.get("selection")
        if selection is None:
            return super()._assess(state)
        context = _assessment_passages(state["question"], selection)
        call = self._call(state, "iterative_evidence_check", ASSESS_INSTRUCTIONS,
                          f"Question: {state['question']}\nPassages:\n{context}", 360)
        try:
            decision = (_assessment_from_json(_first_json_object(call["text"]), call["metadata"])
                        if not call["error"] else
                        EvidenceAssessment("error", (), (), (), "", call["error"], call["metadata"]))
        except ValueError as exc:
            decision = EvidenceAssessment("error", (), (), (), "", str(exc), call["metadata"])
        result = {"sufficient": decision.status == "sufficient",
                  "missing": list(decision.missing),
                  "supported": list(decision.supported),
                  "follow_up_query": decision.follow_up_query,
                  "evidence_status": decision.status,
                  "error": decision.reason if decision.status == "error" else None}
        return {"assessment": result, "model_calls": self._record(state, call),
                "trajectory": _event(state, "assess", **result)}

    def _generate(self, state: AgentState) -> dict:
        if state.get("assessment", {}).get("evidence_status") == "insufficient_evidence":
            return {"answer": "I could not find evidence in the indexed documents to answer this question.",
                    "answer_status": "insufficient_evidence",
                    "trajectory": _event(state, "generate", status="insufficient_evidence")}
        return super()._generate(state)

    def run_seeded(self, question: str, *, started: float,
                   seeds: Sequence[ChunkSearchHit], selection: BalancedSelection,
                   trace: list[dict], first: EvidenceAssessment) -> dict:
        initial: AgentState = {"question": question, "strategy": "hybrid",
            "started": started,
            "assessment": {"sufficient": first.status == "sufficient",
                           "missing": list(first.missing),
                           "supported": list(first.supported),
                           "requirements": list(first.requirements),
                           "follow_up_query": first.follow_up_query,
                           "evidence_status": first.status, "error": None},
            "pending_queries": [], "searched_queries": [question],
            "retrieval_batches": [{"query": question, "hits": list(seeds), "trace": trace}],
            "seed_hits": list(seeds), "selection": selection,
            "answer": "", "model_calls": [first.metadata] if first.metadata else [],
            "trajectory": [], "errors": [], "retrieval_rounds": 0,
            "tool_calls": 1, "answer_revisions": 0}
        try:
            result = self.graph.invoke(initial, {"recursion_limit": 40})
        except Exception as exc:
            return {"question": question, "answer": "", "status": "error",
                    "termination_reason": f"graph_error:{type(exc).__name__}",
                    "errors": [str(exc)], "citation_validity": "not_checked",
                    "cited_ids": [], "model_calls": initial["model_calls"],
                    "retrieval_rounds": 1, "tool_calls": 1,
                    "seed_hits": [asdict(hit) for hit in seeds],
                    "context_hits": [asdict(hit) for hit in selection.hits],
                    "excluded": [asdict(item) for item in selection.excluded],
                    "allocations": [asdict(item) for item in selection.allocations],
                    "context_tokens": selection.context_tokens, "trajectory": [],
                    "latency_seconds": perf_counter() - started}
        final_selection = result.get("selection")
        return {"question": question, "answer": result.get("final_answer", ""),
                "status": result["status"],
                "termination_reason": result["termination_reason"],
                "errors": result.get("errors", []),
                "citation_validity": result.get("citation_validity", "not_checked"),
                "cited_ids": result.get("cited_ids", []),
                "model_calls": result.get("model_calls", []),
                "retrieval_rounds": result.get("retrieval_rounds", 0),
                "tool_calls": result.get("tool_calls", 0),
                "trajectory": result.get("trajectory", []),
                "assessment": result.get("assessment", {}),
                "verification": result.get("verification", {}),
                "seed_hits": [asdict(hit) for hit in result.get("seed_hits", [])],
                "context_hits": [asdict(hit) for hit in final_selection.hits] if final_selection else [],
                "excluded": [asdict(item) for item in final_selection.excluded] if final_selection else [],
                "allocations": [asdict(item) for item in final_selection.allocations] if final_selection else [],
                "context_tokens": final_selection.context_tokens if final_selection else None,
                "latency_seconds": perf_counter() - started}


class EvidenceDrivenRAG:
    """Hybrid/vector fast path plus seeded bounded escalation."""

    def __init__(self, tools: BalancedRetrievalTools, answer_model: OpenAIAnswerModel,
                 client, model: str, limits: AgentLimits = AgentLimits(),
                 fast_path: FastPath = "hybrid"):
        if fast_path not in {"vector", "hybrid"}:
            raise ValueError("V13 fast path must be vector or hybrid")
        self.tools, self.answer_model = tools, answer_model
        self.client, self.model, self.limits = client, model, limits
        self.fast_path = fast_path

    def run(self, question: str) -> dict:
        if not question.strip():
            raise ValueError("Question is required")
        started = perf_counter()
        try:
            seeds, trace = self.tools.search(question, self.fast_path)
            if len(seeds) != 5:
                raise ValueError(f"Retrieval returned {len(seeds)} seeds")
            selection = self.tools.assemble(seeds, self.limits.max_context_tokens)
        except Exception as exc:
            return self._failure(question, started, "retrieval_error", str(exc))
        initial_hits = [asdict(hit) for hit in selection.hits]
        decision = assess_evidence(question, selection, self.client, self.model,
                                   timeout_seconds=min(30, max(1, self.limits.max_execution_seconds -
                                                                (perf_counter() - started))))
        if decision.status == "error":
            return self._failure(question, started, "evidence_assessment_error",
                                 decision.reason, initial_hits, seeds, selection, decision)
        if decision.status == "sufficient":
            answer = ""
            errors = []
            aliased_hits, alias_map = alias_hits(selection)
            try:
                answer = self.answer_model.answer(question, aliased_hits)
            except Exception as exc:
                answer = getattr(exc, "partial_answer", "")
                errors.append(f"{type(exc).__name__}: {exc}")
            generation = (asdict(self.answer_model.last_generation)
                          if self.answer_model.last_generation else None)
            try:
                resolved, cited = resolve_alias_citations(answer, aliased_hits, alias_map)
                validity = "valid" if cited else "invalid: no source citations"
                if not cited:
                    errors.append("no source citations")
            except ValueError as exc:
                resolved = answer
                cited, validity = [], f"invalid: {exc}"
                errors.append(str(exc))
            completed = bool(generation and generation["status"] == "completed" and
                             validity == "valid" and not errors)
            return {"question": question, "answer": resolved,
                    "raw_alias_answer": answer, "alias_map": alias_map,
                    "answer_status": "sufficient" if completed else "partial" if answer else "error",
                    "status": "complete" if completed else "partial" if answer else "error",
                    "termination_reason": "fast_path_evidence_sufficient" if completed else
                    (errors[0] if errors else "generation_incomplete"),
                    "errors": errors, "citation_validity": validity, "cited_ids": cited,
                    "model_calls": ([decision.metadata] if decision.metadata else []) +
                                   ([generation] if generation else []),
                    "retrieval_rounds": 1, "tool_calls": 1,
                    "seed_hits": [asdict(hit) for hit in seeds],
                    "context_hits": initial_hits,
                    "excluded": [asdict(item) for item in selection.excluded],
                    "allocations": [asdict(item) for item in selection.allocations],
                    "context_tokens": selection.context_tokens,
                    "trajectory": [{"node": "retrieve", "strategy": self.fast_path,
                                    "trace": trace},
                                   {"node": "assess", "status": decision.status,
                                    "requirements": decision.requirements},
                                   {"node": "generate", "status": "completed" if completed else "failed"}],
                    "initial_evidence_status": decision.status,
                    "initial_evidence": asdict(decision),
                    "escalated": False,
                    "latency_seconds": perf_counter() - started}
        remaining = self.limits.max_execution_seconds - (perf_counter() - started)
        if remaining < 5 or self.limits.max_llm_calls < 3:
            return self._failure(question, started, "execution_budget_exhausted",
                                 "No budget for evidence escalation", initial_hits,
                                 seeds, selection, decision)
        # run_seeded retains the original start time, so the graph's original
        # execution limit already includes retrieval and fast-path assessment.
        agent = SeededEvidenceAgent(self.tools, self.client, self.model, self.limits)
        row = agent.run_seeded(question, started=started, seeds=seeds,
                               selection=selection, trace=trace, first=decision)
        row["initial_evidence_status"] = decision.status
        row["initial_evidence"] = asdict(decision)
        row["escalated"] = True
        row["answer_status"] = ("sufficient" if row["status"] == "complete" else
                                "insufficient_evidence" if row["status"] == "insufficient" else
                                "partial" if row["status"] == "partial" else "error")
        return row

    def _failure(self, question: str, started: float, reason: str, error: str,
                 hits: list[dict] | None = None,
                 seeds: Sequence[ChunkSearchHit] = (),
                 selection: BalancedSelection | None = None,
                 decision: EvidenceAssessment | None = None) -> dict:
        return {"question": question, "answer": "", "answer_status": "error",
                "status": "error", "termination_reason": reason,
                "errors": [error], "citation_validity": "not_checked",
                "cited_ids": [], "model_calls": [decision.metadata] if decision and decision.metadata else [],
                "retrieval_rounds": 1 if selection else 0,
                "tool_calls": 1 if selection else 0,
                "seed_hits": [asdict(hit) for hit in seeds],
                "context_hits": hits or [],
                "excluded": [asdict(item) for item in selection.excluded] if selection else [],
                "allocations": [asdict(item) for item in selection.allocations] if selection else [],
                "context_tokens": selection.context_tokens if selection else None,
                "trajectory": [{"node": "error", "reason": reason, "error": error}],
                "initial_evidence_status": decision.status if decision else "error",
                "initial_evidence": asdict(decision) if decision else {},
                "escalated": False, "latency_seconds": perf_counter() - started}
