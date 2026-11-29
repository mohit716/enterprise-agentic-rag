"""Opt-in V12 router and evidence-aware LangGraph variant.

The deterministic route uses only question text. The LLM route makes one small
classification call and falls back to that deterministic route on API failure.
Neither route receives evaluation labels, expected IDs, or reference answers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import re
from time import perf_counter
from typing import Literal

from .agentic import AgentState, BoundedAgenticRAG, _clean_queries, _event, _json_object
from .providers import OpenAIAnswerModel, SearchHit, answer_citations


Route = Literal["conventional", "agentic"]


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    reason: str
    latency_seconds: float
    model_calls: tuple[dict, ...] = ()
    error: str | None = None


def deterministic_route(question: str) -> RouteDecision:
    """Conservative syntax-based routing; all thresholds are configuration-free."""
    started = perf_counter()
    text = " ".join(question.split())
    if not text:
        raise ValueError("Question is required")
    lower = text.casefold()
    # Multiple independent asks or explicit comparison need source synthesis.
    multipart = (len(re.findall(r"\band\b", lower)) >= 2 or
                 bool(re.search(r"\b(versus|vs\.?|compare|across|between)\b", lower)))
    enumerated = len(re.findall(r"(?:^|\s)[1-9][.)]\s", text)) >= 2
    question_marks = text.count("?") >= 2
    broad = bool(re.search(r"\b(all|end.to.end|cross.account|multi.source|multiple documents|ambiguous|uncertain|insufficient evidence)\b", lower))
    identifier = bool(re.search(r"\b\w+_\w+\b", text))
    route: Route = "agentic" if (enumerated or question_marks or broad or multipart or
                                  text.count(",") >= 2 or identifier) else "conventional"
    reason = "multi_requirement_or_ambiguous" if route == "agentic" else "single_direct_request"
    return RouteDecision(route, reason, perf_counter() - started)


def llm_route(question: str, client, model: str, *, timeout_seconds: float = 10) -> RouteDecision:
    fallback = deterministic_route(question)
    started = perf_counter()
    try:
        response = client.responses.create(
            model=model, store=False, reasoning={"effort": "none"},
            max_output_tokens=120, timeout=timeout_seconds,
            instructions=("Classify retrieval complexity. Return only JSON with route "
                          "('conventional' or 'agentic') and reason. Use agentic for "
                          "multi-source synthesis, genuine ambiguity around an exact technical "
                          "identifier, or three or more independently requested requirements. "
                          "Use conventional for direct "
                          "single-source questions. Do not answer the question."),
            input=question,
        )
        usage = response.usage
        details = getattr(usage, "input_tokens_details", None)
        output_details = getattr(usage, "output_tokens_details", None)
        incomplete = getattr(response, "incomplete_details", None)
        metadata = {"purpose": "routing", "response_id": response.id,
                    "status": response.status,
                    "incomplete_reason": getattr(incomplete, "reason", None),
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "cached_input_tokens": getattr(details, "cached_tokens", None),
                    "output_tokens": getattr(usage, "output_tokens", None),
                    "reasoning_tokens": getattr(output_details, "reasoning_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                    "latency_seconds": perf_counter() - started}
        if response.status != "completed":
            return RouteDecision(fallback.route, "router_incomplete_fallback",
                                 perf_counter() - started, (metadata,), response.status)
        parsed = _json_object(response.output_text or "")
        if parsed.get("route") not in {"conventional", "agentic"}:
            raise ValueError("Router returned an unknown route")
        return RouteDecision(parsed["route"], str(parsed.get("reason", ""))[:160],
                             perf_counter() - started, (metadata,))
    except Exception as exc:
        return RouteDecision(fallback.route, "router_error_fallback",
                             perf_counter() - started, (), f"{type(exc).__name__}: {exc}")


def query_signature(query: str) -> frozenset[str]:
    """Ignore punctuation, case, and word order when detecting repeated searches."""
    return frozenset(re.findall(r"[a-z0-9]+", query.casefold()))


def equivalent_query(candidate: str, previous: list[str]) -> bool:
    tokens = query_signature(candidate)
    for earlier in previous:
        old = query_signature(earlier)
        if tokens == old or (tokens and old and len(tokens & old) / len(tokens | old) >= .85):
            return True
    return False


def _technical_terms(question: str) -> list[str]:
    terms = re.findall(r"`([^`]+)`|\b([\w.-]*(?:[_/0-9][\w./-]*|[A-Z]{2,}[\w./-]*))\b", question)
    return list(dict.fromkeys(value for pair in terms for value in pair if value))[:12]


class EvidenceAwareAgenticRAG(BoundedAgenticRAG):
    """V12-only assessment/reformulation policy; V11 class remains unchanged."""

    def _analyze(self, state: AgentState) -> dict:
        update = super()._analyze(state)
        terms = _technical_terms(state["question"])
        queries = []
        for query in update["pending_queries"]:
            additions = [term for term in terms if term.casefold() not in query.casefold()]
            adjusted = (query + " " + " ".join(additions)).strip()[:400]
            if not equivalent_query(adjusted, queries):
                queries.append(adjusted)
        update["pending_queries"] = queries or [state["question"]]
        update["plan"]["subqueries"] = update["pending_queries"]
        return update

    def _retrieve(self, state: AgentState) -> dict:
        previous = list(state.get("searched_queries", []))
        pending = []
        for query in state.get("pending_queries", []):
            if not equivalent_query(query, previous + pending):
                pending.append(query)
        return super()._retrieve({**state, "pending_queries": pending})

    def _assess(self, state: AgentState) -> dict:
        selection = state.get("selection")
        if selection is None:
            return super()._assess(state)
        if len(state.get("model_calls", [])) >= self.limits.max_llm_calls - 2:
            return super()._assess(state)
        from .agentic import alias_hits
        hits, _ = alias_hits(selection)
        context = "\n\n".join(f"[{hit.doc_id}] {hit.title}\n{hit.content}" for hit in hits)
        call = self._call(state, "required_evidence_assessment",
            "Assess only the facts explicitly requested by the user. Distinguish "
            "required missing evidence from merely optional background. A requirement "
            "is supported when any passage contains enough evidence to answer it; do not "
            "demand every possible detail. Return only JSON with sufficient (boolean), "
            "required_missing (list), optional_missing (list), and follow_up_query "
            "(precise query for required_missing only). Do not answer or invent facts.",
            f"Question: {state['question']}\nRequirements: "
            f"{json.dumps(state['plan']['requirements'])}\nPassages:\n{context}", 320)
        try:
            parsed = _json_object(call["text"]) if not call["error"] else {}
        except ValueError:
            parsed = {}
        required = _clean_queries(parsed.get("required_missing"), limit=8, fallback="")
        required = [value for value in required if value]
        optional = _clean_queries(parsed.get("optional_missing"), limit=8, fallback="")
        optional = [value for value in optional if value]
        followup = parsed.get("follow_up_query")
        # A bare negative with no named required gap is not actionable evidence
        # insufficiency; the later answer verifier can still reject omissions.
        assessment = {"sufficient": not required and not call["error"],
                      "missing": required, "optional_missing": optional,
                      "follow_up_query": followup[:400] if isinstance(followup, str) and required else "",
                      "error": call["error"]}
        return {"assessment": assessment, "model_calls": self._record(state, call),
                "trajectory": _event(state, "assess", **assessment)}

    def _reformulate(self, state: AgentState) -> dict:
        gap = state["assessment"].get("missing", [])
        focused = " ".join(state["assessment"].get("follow_up_query", "").split())
        if not focused and gap:
            focused = str(gap[0])
        # The original wording retains names, exact API paths, and identifiers.
        query = (f"{state['question']} Focus: {focused}")[:400]
        if not focused or equivalent_query(query, state.get("searched_queries", [])):
            return {"pending_queries": [],
                    "trajectory": _event(state, "reformulate", query=query,
                                          reason="equivalent_query_or_no_required_gap")}
        return {"pending_queries": [query],
                "trajectory": _event(state, "reformulate", query=query,
                                      preserved_terms=_technical_terms(state["question"]))}

    def _finalize(self, state: AgentState) -> dict:
        update = super()._finalize(state)
        assessment = state.get("assessment", {})
        verification = state.get("verification", {})
        if (update["status"] == "partial" and
            update["termination_reason"] == "insufficient_evidence" and
            state.get("answer_status") == "completed" and
            not assessment.get("missing") and
            verification.get("complete") is True and
            not verification.get("missing_evidence") and
            update["citation_validity"] == "valid"):
            update["status"] = "complete"
            update["termination_reason"] = "evidence_verified_no_required_gap"
            update["trajectory"][-1].update(status="complete",
                                              reason="evidence_verified_no_required_gap")
        return update


class AdaptiveRAG:
    """Execute either V10 vector/revised prompt or V12 evidence-aware agent."""

    def __init__(self, tools, conventional: OpenAIAnswerModel,
                 agent: EvidenceAwareAgenticRAG, client, model: str):
        self.tools = tools
        self.conventional = conventional
        self.agent = agent
        self.client = client
        self.model = model

    def run(self, question: str, router: Literal["deterministic", "llm"] = "deterministic") -> dict:
        started = perf_counter()
        decision = (deterministic_route(question) if router == "deterministic" else
                    llm_route(question, self.client, self.model))
        if decision.route == "agentic":
            result = self._bounded_agent(question, started)
        else:
            result = self._conventional(question)
            if self._needs_evidence_escalation(result):
                first = result
                result = self._bounded_agent(question, started)
                result["model_calls"] = first["model_calls"] + result["model_calls"]
                result["tool_calls"] += first["tool_calls"]
                result["retrieval_rounds"] += first["retrieval_rounds"]
                result["trajectory"] = first["trajectory"] + [
                    {"node": "escalate", "reason": "conventional_insufficient_evidence"}
                ] + result["trajectory"]
                result["prior_conventional_answer"] = first["answer"]
                result["prior_conventional_errors"] = first["errors"]
                decision = replace(decision, route="agentic",
                                   reason="conventional_insufficient_evidence")
        result.update({"routing_mode": router, "route": decision.route,
                       "route_reason": decision.reason,
                       "routing_latency_seconds": decision.latency_seconds,
                       "routing_error": decision.error,
                       "model_calls": list(decision.model_calls) + result["model_calls"],
                       "latency_seconds": perf_counter() - started})
        return result

    def _bounded_agent(self, question: str, started: float) -> dict:
        remaining = self.agent.limits.max_execution_seconds - (perf_counter() - started)
        if remaining < 5:
            return {"question": question, "answer": "", "status": "partial",
                    "termination_reason": "adaptive_execution_time_limit",
                    "errors": ["adaptive_execution_time_limit"],
                    "citation_validity": "not_checked", "cited_ids": [],
                    "model_calls": [], "retrieval_rounds": 0, "tool_calls": 0,
                    "context_hits": [], "seed_hits": [], "excluded": [],
                    "allocations": [], "context_tokens": None, "trajectory": []}
        if remaining >= self.agent.limits.max_execution_seconds - .1:
            return self.agent.run(question, "hybrid")
        bounded = EvidenceAwareAgenticRAG(
            self.tools, self.client, self.model,
            replace(self.agent.limits, max_execution_seconds=remaining))
        return bounded.run(question, "hybrid")

    @staticmethod
    def _needs_evidence_escalation(row: dict) -> bool:
        if row["status"] != "complete" or row["citation_validity"] != "valid":
            return True
        answer = row["answer"].casefold()
        return bool(re.search(
            r"\bi (?:do not|don't) know\b|\b(?:(?:the|supplied|retrieved|provided) )?"
            r"documents? (?:do not|don't|cannot|can't) (?:\w+ )?"
            r"(?:say|specify|contain|provide|define|describe|address|cover|explain)\b|"
            r"\b(?:insufficient|not enough|no) evidence\b", answer))

    def _conventional(self, question: str) -> dict:
        errors = []
        try:
            seeds, trace = self.tools.search(question, "vector")
            selection = self.tools.assemble(seeds, self.agent.limits.max_context_tokens)
            hits = list(selection.hits)
        except Exception as exc:
            return {"question": question, "answer": "", "status": "failed",
                    "termination_reason": "retrieval_error", "errors": [str(exc)],
                    "citation_validity": "not_checked", "cited_ids": [],
                    "model_calls": [], "retrieval_rounds": 1, "tool_calls": 1,
                    "context_hits": [], "seed_hits": [], "excluded": [],
                    "allocations": [], "context_tokens": None, "trajectory": []}
        answer = ""
        try:
            answer = self.conventional.answer(question, hits)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            answer = getattr(exc, "partial_answer", "")
        metadata = asdict(self.conventional.last_generation) if self.conventional.last_generation else None
        try:
            cited = answer_citations(answer, hits)
            validity = "valid"
        except ValueError as exc:
            cited, validity = [], f"invalid: {exc}"
            errors.append(str(exc))
        complete = bool(metadata and metadata["status"] == "completed" and not errors)
        return {"question": question, "answer": answer, "status": "complete" if complete else
                ("partial" if answer else "failed"),
                "termination_reason": "response_completed" if complete else
                ((metadata or {}).get("incomplete_reason") or (errors[0] if errors else "unknown")),
                "errors": errors, "citation_validity": validity, "cited_ids": cited,
                "model_calls": [metadata] if metadata else [],
                "retrieval_rounds": 1, "tool_calls": 1,
                "seed_hits": [asdict(hit) for hit in seeds],
                "context_hits": [asdict(hit) for hit in hits],
                "excluded": [asdict(span) for span in selection.excluded],
                "allocations": [asdict(item) for item in selection.allocations],
                "context_tokens": selection.context_tokens,
                "trajectory": [{"node": "conventional_retrieval", "trace": trace}]}
