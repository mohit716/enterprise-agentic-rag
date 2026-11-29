"""Bounded LangGraph RAG over the existing chunk index and V8 context assembler.

The graph sees only the user's question and retrieved source material. Planning,
assessment, and verification never receive evaluation IDs, anchors, or answers.
No existing pipeline default is changed by importing this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
import re
from time import perf_counter
from typing import Any, Literal, Sequence, TypedDict

from langgraph.graph import END, START, StateGraph

from .balanced_context import BalancedSelection, assemble_balanced_context
from .chunk_search import ChunkSearchHit, PgvectorChunkSearch
from .context_expansion import IndexedSpan
from .hybrid_search import PgvectorHybridSearch
from .providers import (
    AzuriteBlobStorage, SearchHit, SentenceTransformerEmbeddings,
    answer_citations, connect_local_postgres,
)


RetrievalStrategy = Literal["vector", "hybrid"]


@dataclass(frozen=True)
class AgentLimits:
    max_additional_retrieval_iterations: int = 2
    max_llm_calls: int = 8
    max_tool_calls: int = 9
    max_context_tokens: int = 6000
    max_output_tokens: int = 2048
    max_total_output_tokens: int = 4096
    max_execution_seconds: float = 90.0
    max_subqueries: int = 3

    def __post_init__(self):
        if (not 0 <= self.max_additional_retrieval_iterations <= 5 or
            self.max_llm_calls < 2 or self.max_tool_calls < 1 or
            self.max_context_tokens < 1000 or self.max_output_tokens < 128 or
            self.max_total_output_tokens < self.max_output_tokens or
            self.max_execution_seconds < 5 or not 1 <= self.max_subqueries <= 5):
            raise ValueError("Invalid bounded-agent limits")


def configured_agent_limits(environ: dict[str, str] | None = None) -> AgentLimits:
    """Opt-in runtime limits; the recorded V11 evaluation uses frozen defaults."""
    env = os.environ if environ is None else environ
    return AgentLimits(
        max_additional_retrieval_iterations=int(env.get("RAG_AGENT_MAX_ADDITIONAL_ITERATIONS", "2")),
        max_llm_calls=int(env.get("RAG_AGENT_MAX_LLM_CALLS", "8")),
        max_tool_calls=int(env.get("RAG_AGENT_MAX_TOOL_CALLS", "9")),
        max_context_tokens=int(env.get("RAG_AGENT_MAX_CONTEXT_TOKENS", "6000")),
        max_output_tokens=int(env.get("RAG_AGENT_MAX_OUTPUT_TOKENS", "2048")),
        max_total_output_tokens=int(env.get("RAG_AGENT_MAX_TOTAL_OUTPUT_TOKENS", "4096")),
        max_execution_seconds=float(env.get("RAG_AGENT_MAX_EXECUTION_SECONDS", "90")),
        max_subqueries=int(env.get("RAG_AGENT_MAX_SUBQUERIES", "3")),
    )


class AgentState(TypedDict, total=False):
    question: str
    strategy: RetrievalStrategy
    started: float
    plan: dict
    pending_queries: list[str]
    searched_queries: list[str]
    retrieval_batches: list[dict]
    seed_hits: list[ChunkSearchHit]
    selection: BalancedSelection | None
    assessment: dict
    verification: dict
    answer: str
    answer_status: str
    alias_map: dict[str, str]
    final_answer: str
    cited_ids: list[str]
    citation_validity: str
    status: str
    termination_reason: str
    retrieval_rounds: int
    tool_calls: int
    model_calls: list[dict]
    trajectory: list[dict]
    answer_revisions: int
    errors: list[str]


def _event(state: AgentState, node: str, **details) -> list[dict]:
    return state.get("trajectory", []) + [{"node": node, "elapsed_seconds":
            round(perf_counter() - state["started"], 3), **details}]


def _json_object(text: str) -> dict:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", candidate)
        parsed = json.loads(match.group()) if match else None
    if not isinstance(parsed, dict):
        raise ValueError("Model did not return a JSON object")
    return parsed


def _clean_queries(values: Any, *, limit: int, fallback: str) -> list[str]:
    if not isinstance(values, list):
        return [fallback]
    cleaned = []
    for value in values:
        if isinstance(value, str) and value.strip():
            query = " ".join(value.split())[:400]
            if query.casefold() not in {item.casefold() for item in cleaned}:
                cleaned.append(query)
        if len(cleaned) >= limit:
            break
    return cleaned or [fallback]


def alias_hits(selection: BalancedSelection) -> tuple[list[SearchHit], dict[str, str]]:
    """Assign short stable aliases by V8 parent rank, never by expected IDs."""
    alias_map = {f"S{index}": allocation.doc_id
                 for index, allocation in enumerate(selection.allocations, 1)}
    reverse = {doc_id: alias for alias, doc_id in alias_map.items()}
    hits = [SearchHit(reverse[hit.doc_id], hit.chunk_id, hit.source_type,
                      hit.title, hit.content, hit.distance)
            for hit in selection.hits]
    return hits, alias_map


def resolve_alias_citations(answer: str, alias_hits_for_validation: Sequence[SearchHit],
                            alias_map: dict[str, str]) -> tuple[str, list[str]]:
    aliases = answer_citations(answer, alias_hits_for_validation)
    resolved = re.sub(r"\[(S[1-9][0-9]*)\]",
                      lambda match: f"[{alias_map[match.group(1)]}]", answer)
    originals = [SearchHit(doc_id, doc_id, "source", "", "", 0)
                 for doc_id in alias_map.values()]
    cited = answer_citations(resolved, originals)
    if sorted(alias_map[alias] for alias in aliases) != cited:
        raise ValueError("Citation alias mapping differs from source IDs")
    return resolved, cited


class BalancedRetrievalTools:
    """Reusable vector/hybrid retrieval over the frozen V5 chunk index."""

    def __init__(self, dsn: str, embedding: SentenceTransformerEmbeddings,
                 storage: AzuriteBlobStorage, *, max_chars_per_hit: int = 12000):
        self.embedding = embedding
        self.storage = storage
        self.max_chars_per_hit = max_chars_per_hit
        self.db = connect_local_postgres(dsn)
        self.semantic = PgvectorChunkSearch(dsn, embedding.dimension)
        self.hybrid = PgvectorHybridSearch(dsn, self.semantic, strategy="hybrid",
                                           candidate_limit=20, rrf_k=60)

    def close(self) -> None:
        self.hybrid.close()
        self.semantic.close()
        self.db.close()

    def search_vector(self, question: str) -> tuple[list[ChunkSearchHit], list[dict]]:
        vector = self.embedding.encode([question])[0]
        hits = self.semantic.search(vector, limit=5)
        return hits, [{"chunk_id": hit.chunk_id, "doc_id": hit.doc_id,
                       "rank": rank, "similarity": 1 - hit.distance}
                      for rank, hit in enumerate(hits, 1)]

    def search_hybrid(self, question: str) -> tuple[list[ChunkSearchHit], list[dict]]:
        vector = self.embedding.encode([question])[0]
        hits = self.hybrid.search(question, vector, limit=5)
        return hits, [asdict(item) for item in self.hybrid.last_trace]

    def search(self, question: str, strategy: RetrievalStrategy):
        if strategy == "vector":
            return self.search_vector(question)
        if strategy == "hybrid":
            return self.search_hybrid(question)
        raise ValueError(f"Unsupported retrieval strategy: {strategy}")

    def _chunks(self, doc_id: str) -> list[IndexedSpan]:
        cursor = self.db.cursor()
        cursor.execute("""SELECT doc_id, chunk_id, chunk_index, token_start,
            token_end, char_start, char_end FROM document_chunks
            WHERE doc_id = %s ORDER BY chunk_index""", (doc_id,))
        return [IndexedSpan(*row) for row in cursor.fetchall()]

    def assemble(self, seeds: Sequence[ChunkSearchHit], budget_tokens: int) -> BalancedSelection:
        return assemble_balanced_context(
            seeds, budget_tokens=budget_tokens,
            count_tokens=lambda value: len(self.embedding.tokenizer.encode(
                value, add_special_tokens=False, truncation=False, verbose=False)),
            get_document=self.storage.get, get_chunks=self._chunks,
            max_chars_per_hit=self.max_chars_per_hit,
        )


def _select_seeds(batches: Sequence[dict]) -> list[ChunkSearchHit]:
    """Round-robin across newest subqueries so reformulations get a seed."""
    selected: list[ChunkSearchHit] = []
    seen = set()
    ordered = list(reversed(batches))
    for rank in range(5):
        for batch in ordered:
            hits = batch["hits"]
            if rank < len(hits) and hits[rank].chunk_id not in seen:
                selected.append(hits[rank])
                seen.add(hits[rank].chunk_id)
                if len(selected) == 5:
                    return selected
    return selected


class BoundedAgenticRAG:
    """A source-grounded, bounded planning/retrieval/verification state graph."""

    def __init__(self, tools: BalancedRetrievalTools, client, model: str,
                 limits: AgentLimits = AgentLimits()):
        if not model:
            raise ValueError("An answer model is required")
        self.tools = tools
        self.client = client
        self.model = model
        self.limits = limits
        graph = StateGraph(AgentState)
        for name, node in (("analyze", self._analyze), ("retrieve", self._retrieve),
                           ("assess", self._assess), ("reformulate", self._reformulate),
                           ("generate", self._generate), ("verify", self._verify),
                           ("revise", self._revise), ("finalize", self._finalize)):
            graph.add_node(name, node)
        graph.add_edge(START, "analyze")
        graph.add_edge("analyze", "retrieve")
        graph.add_edge("retrieve", "assess")
        graph.add_conditional_edges("assess", self._after_assess,
                                    {"retry": "reformulate", "answer": "generate"})
        graph.add_conditional_edges("reformulate", self._after_reformulate,
                                    {"retry": "retrieve", "answer": "generate"})
        graph.add_edge("generate", "verify")
        graph.add_conditional_edges("verify", self._after_verify,
                                    {"revise": "revise", "finish": "finalize"})
        graph.add_edge("revise", "verify")
        graph.add_edge("finalize", END)
        self.graph = graph.compile()

    def _remaining_seconds(self, state: AgentState) -> float:
        return self.limits.max_execution_seconds - (perf_counter() - state["started"])

    def _call(self, state: AgentState, purpose: str, instructions: str,
              input_text: str, requested_tokens: int) -> dict:
        prior = state.get("model_calls", [])
        if len(prior) >= self.limits.max_llm_calls:
            return {"text": "", "error": "llm_call_limit", "metadata": None}
        remaining_output = self.limits.max_total_output_tokens - sum(
            (item.get("output_tokens") or 0) for item in prior)
        if remaining_output < 64:
            return {"text": "", "error": "total_output_token_limit", "metadata": None}
        remaining_time = self._remaining_seconds(state)
        if remaining_time <= 1:
            return {"text": "", "error": "execution_time_limit", "metadata": None}
        started = perf_counter()
        try:
            response = self.client.responses.create(
                model=self.model, instructions=instructions, input=input_text,
                reasoning={"effort": "none"},
                max_output_tokens=min(requested_tokens, remaining_output,
                                      self.limits.max_output_tokens),
                store=False, timeout=min(remaining_time, 60),
            )
        except Exception as exc:
            return {"text": "", "error": f"{type(exc).__name__}: {exc}",
                    "metadata": {"purpose": purpose, "latency_seconds": perf_counter() - started}}
        usage = response.usage
        details = getattr(usage, "input_tokens_details", None)
        output_details = getattr(usage, "output_tokens_details", None)
        incomplete = getattr(response, "incomplete_details", None)
        metadata = {"purpose": purpose, "response_id": response.id,
                    "status": response.status,
                    "incomplete_reason": getattr(incomplete, "reason", None),
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "cached_input_tokens": getattr(details, "cached_tokens", None),
                    "output_tokens": getattr(usage, "output_tokens", None),
                    "reasoning_tokens": getattr(output_details, "reasoning_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                    "latency_seconds": perf_counter() - started}
        return {"text": response.output_text or "", "metadata": metadata,
                "error": None if response.status == "completed" else
                f"response_{response.status}:{metadata['incomplete_reason']}"}

    @staticmethod
    def _record(state: AgentState, call: dict) -> list[dict]:
        return state.get("model_calls", []) + ([call["metadata"]] if call["metadata"] else [])

    def _analyze(self, state: AgentState) -> dict:
        call = self._call(state, "query_analysis",
            "Analyze the question for source retrieval. Return only JSON with keys "
            "requirements (short list of requested facts) and subqueries (one to three "
            "independent search queries). Decompose multi-part questions. Do not answer.",
            state["question"], 300)
        try:
            parsed = _json_object(call["text"]) if not call["error"] else {}
        except ValueError:
            parsed = {}
        queries = _clean_queries(parsed.get("subqueries"),
                                 limit=self.limits.max_subqueries, fallback=state["question"])
        requirements = _clean_queries(parsed.get("requirements"), limit=8,
                                      fallback=state["question"])
        plan = {"requirements": requirements, "subqueries": queries,
                "analysis_error": call["error"]}
        return {"plan": plan, "pending_queries": queries,
                "model_calls": self._record(state, call),
                "trajectory": _event(state, "analyze", subqueries=queries,
                                      requirements=requirements, error=call["error"])}

    def _retrieve(self, state: AgentState) -> dict:
        batches = list(state.get("retrieval_batches", []))
        searched = list(state.get("searched_queries", []))
        tool_calls = state.get("tool_calls", 0)
        events = list(state.get("trajectory", []))
        errors = list(state.get("errors", []))
        for query in state.get("pending_queries", []):
            if self._remaining_seconds(state) <= 1:
                errors.append("execution_time_limit")
                break
            if tool_calls >= self.limits.max_tool_calls:
                errors.append("retrieval_tool_call_limit")
                break
            started = perf_counter()
            tool_calls += 1
            try:
                hits, trace = self.tools.search(query, state["strategy"])
            except Exception as exc:
                errors.append(f"retrieval:{type(exc).__name__}: {exc}")
                events.append({"node": "retrieve_tool", "query": query,
                               "error": f"{type(exc).__name__}: {exc}"})
                break
            searched.append(query)
            batches.append({"query": query, "hits": hits, "trace": trace})
            events.append({"node": "retrieve_tool", "query": query,
                           "ranked_parents": list(dict.fromkeys(hit.doc_id for hit in hits)),
                           "chunk_ids": [hit.chunk_id for hit in hits],
                           "latency_seconds": round(perf_counter() - started, 3)})
        seeds = _select_seeds(batches)
        selection = None
        if len(seeds) == 5:
            try:
                selection = self.tools.assemble(seeds, self.limits.max_context_tokens)
            except Exception as exc:
                errors.append(f"context_assembly:{type(exc).__name__}: {exc}")
        else:
            errors.append(f"retrieval_returned_{len(seeds)}_seeds")
        events.append({"node": "retrieve", "round": state.get("retrieval_rounds", 0) + 1,
                       "seed_parents": list(dict.fromkeys(hit.doc_id for hit in seeds)),
                       "context_tokens": selection.context_tokens if selection else None,
                       "excluded_spans": len(selection.excluded) if selection else None})
        return {"retrieval_batches": batches, "searched_queries": searched,
                "pending_queries": [], "seed_hits": seeds, "selection": selection,
                "retrieval_rounds": state.get("retrieval_rounds", 0) + 1,
                "tool_calls": tool_calls, "errors": errors, "trajectory": events}

    def _assess(self, state: AgentState) -> dict:
        selection = state.get("selection")
        if selection is None:
            assessment = {"sufficient": False, "missing": ["No usable retrieved evidence"],
                          "follow_up_query": ""}
            return {"assessment": assessment,
                    "trajectory": _event(state, "assess", **assessment)}
        if len(state.get("model_calls", [])) >= self.limits.max_llm_calls - 2:
            assessment = {"sufficient": False, "missing": ["Assessment skipped at LLM call limit"],
                          "follow_up_query": ""}
            return {"assessment": assessment,
                    "trajectory": _event(state, "assess", **assessment)}
        alias_context, _ = alias_hits(selection)
        context = "\n\n".join(f"[{hit.doc_id}] {hit.title}\n{hit.content}" for hit in alias_context)
        call = self._call(state, "evidence_sufficiency",
            "Assess whether supplied passages support every requested requirement. "
            "Return only JSON: sufficient (boolean), missing (short list of unsupported "
            "requirements), follow_up_query (one precise source-search query if missing). "
            "Do not answer the question or invent source facts.",
            f"Question: {state['question']}\nRequirements: "
            f"{json.dumps(state['plan']['requirements'])}\nPassages:\n{context}", 320)
        try:
            parsed = _json_object(call["text"]) if not call["error"] else {}
        except ValueError:
            parsed = {}
        missing = parsed.get("missing") if isinstance(parsed.get("missing"), list) else []
        missing = [str(value)[:180] for value in missing[:8]]
        followup = parsed.get("follow_up_query")
        assessment = {"sufficient": parsed.get("sufficient") is True and not call["error"],
                      "missing": missing, "follow_up_query": followup[:400] if isinstance(followup, str) else "",
                      "error": call["error"]}
        return {"assessment": assessment, "model_calls": self._record(state, call),
                "trajectory": _event(state, "assess", **assessment)}

    def _after_assess(self, state: AgentState) -> str:
        assessment = state["assessment"]
        if (not assessment["sufficient"] and state.get("selection") is not None and
            state["retrieval_rounds"] <= self.limits.max_additional_retrieval_iterations and
            assessment.get("follow_up_query") and
            len(state.get("model_calls", [])) < self.limits.max_llm_calls - 2 and
            self._remaining_seconds(state) > 5):
            return "retry"
        return "answer"

    def _reformulate(self, state: AgentState) -> dict:
        query = " ".join(state["assessment"]["follow_up_query"].split())[:400]
        old = {item.casefold() for item in state.get("searched_queries", [])}
        if not query or query.casefold() in old:
            return {"pending_queries": [],
                    "trajectory": _event(state, "reformulate", query=query,
                                          reason="query_already_tried")}
        return {"pending_queries": [query],
                "trajectory": _event(state, "reformulate", query=query)}

    @staticmethod
    def _after_reformulate(state: AgentState) -> str:
        return "retry" if state.get("pending_queries") else "answer"

    def _answer_prompt(self, state: AgentState, *, revision_feedback: str = "") -> tuple[str, str, dict]:
        selection = state["selection"]
        if selection is None:
            return "", "", {}
        hits, alias_map = alias_hits(selection)
        context = "\n\n".join(f"[{hit.doc_id}] {hit.title}\n{hit.content}"
                                   for hit in hits)
        assessment = state.get("assessment", {})
        instructions = (
            "Answer using only the supplied documents. Cover every requested part, "
            "including requirements, conditions, artifacts, and actions supported by the "
            "passages. Cite supported claims with the short source alias exactly as shown, "
            "such as [S1]. Do not copy or invent original document IDs. If evidence for a "
            "requested part is missing, identify that part and give only the supported "
            "findings. Keep the answer concise enough to finish within the output limit."
        )
        prompt = f"Documents:\n{context}\n\nQuestion: {state['question']}"
        if assessment.get("missing"):
            prompt += "\n\nEvidence assessment gaps to handle explicitly: " + json.dumps(assessment["missing"])
        if revision_feedback:
            prompt += "\n\nPrevious answer:\n" + state["answer"]
            prompt += "\n\nMissing supported points to add: " + revision_feedback
        return instructions, prompt, alias_map

    def _generate(self, state: AgentState) -> dict:
        if state.get("selection") is None:
            answer = "The retrieved documents do not provide enough evidence to answer."
            return {"answer": answer, "answer_status": "insufficient_evidence",
                    "trajectory": _event(state, "generate", status="insufficient_evidence")}
        instructions, prompt, alias_map = self._answer_prompt(state)
        call = self._call(state, "answer_generation", instructions, prompt,
                          self.limits.max_output_tokens)
        answer = call["text"].strip()
        return {"answer": answer, "alias_map": alias_map,
                "answer_status": "completed" if not call["error"] and answer else
                                 (call["error"] or "empty_answer"),
                "model_calls": self._record(state, call),
                "errors": state.get("errors", []) + ([call["error"]] if call["error"] else []),
                "trajectory": _event(state, "generate", status=
                                      "completed" if not call["error"] and answer else call["error"],
                                      answer_chars=len(answer))}

    def _verify(self, state: AgentState) -> dict:
        if state.get("answer_status") != "completed":
            return {"verification": {"complete": False, "missing_supported": [],
                                      "missing_evidence": ["Answer did not complete"]},
                    "trajectory": _event(state, "verify", skipped=state.get("answer_status"))}
        if len(state.get("model_calls", [])) >= self.limits.max_llm_calls:
            return {"verification": {"complete": False, "missing_supported": [],
                                      "missing_evidence": ["LLM call limit prevented verification"]},
                    "trajectory": _event(state, "verify", skipped="llm_call_limit")}
        selection = state["selection"]
        hits, _ = alias_hits(selection)
        context = "\n\n".join(f"[{hit.doc_id}] {hit.title}\n{hit.content}" for hit in hits)
        call = self._call(state, "answer_verification",
            "Check whether the answer covers each requested part using only the passages. "
            "Return only JSON: complete (boolean), missing_supported (list of facts "
            "present in passages but omitted by answer), missing_evidence (list of "
            "requested parts absent from passages). Do not add new facts.",
            f"Question: {state['question']}\nRequirements: {json.dumps(state['plan']['requirements'])}"
            f"\nPassages:\n{context}\nAnswer:\n{state['answer']}", 300)
        try:
            parsed = _json_object(call["text"]) if not call["error"] else {}
        except ValueError:
            parsed = {}
        verification = {"complete": parsed.get("complete") is True and not call["error"],
                        "missing_supported": [str(x)[:180] for x in parsed.get("missing_supported", [])[:8]]
                        if isinstance(parsed.get("missing_supported"), list) else [],
                        "missing_evidence": [str(x)[:180] for x in parsed.get("missing_evidence", [])[:8]]
                        if isinstance(parsed.get("missing_evidence"), list) else [],
                        "error": call["error"]}
        return {"verification": verification, "model_calls": self._record(state, call),
                "trajectory": _event(state, "verify", **verification)}

    def _after_verify(self, state: AgentState) -> str:
        check = state.get("verification", {})
        if (state.get("answer_status") == "completed" and
            check.get("missing_supported") and state.get("answer_revisions", 0) < 1 and
            len(state.get("model_calls", [])) < self.limits.max_llm_calls and
            self._remaining_seconds(state) > 5):
            return "revise"
        return "finish"

    def _revise(self, state: AgentState) -> dict:
        feedback = json.dumps(state["verification"]["missing_supported"])
        instructions, prompt, _ = self._answer_prompt(state, revision_feedback=feedback)
        call = self._call(state, "answer_revision", instructions, prompt,
                          self.limits.max_output_tokens)
        answer = call["text"].strip()
        return {"answer": answer or state["answer"],
                "answer_status": "completed" if not call["error"] and answer else
                                 (call["error"] or "empty_revision"),
                "answer_revisions": state.get("answer_revisions", 0) + 1,
                "model_calls": self._record(state, call),
                "errors": state.get("errors", []) + ([call["error"]] if call["error"] else []),
                "trajectory": _event(state, "revise", status=call["error"] or "completed")}

    def _finalize(self, state: AgentState) -> dict:
        answer = state.get("answer", "")
        selection = state.get("selection")
        alias_map = state.get("alias_map", {})
        cited = []
        citation_validity = "not_applicable" if selection is None else "valid"
        errors = list(state.get("errors", []))
        resolved = answer
        if selection is not None:
            hits, _ = alias_hits(selection)
            try:
                resolved, cited = resolve_alias_citations(answer, hits, alias_map)
                if not cited and state.get("answer_status") == "completed":
                    raise ValueError("Supported answer has no document citations")
            except ValueError as exc:
                citation_validity = f"invalid: {exc}"
                errors.append(str(exc))
        assessment = state.get("assessment", {})
        verification = state.get("verification", {})
        if state.get("answer_status") == "insufficient_evidence":
            status, reason = "insufficient", "insufficient_evidence"
        elif state.get("answer_status") != "completed":
            status = "partial" if answer else "failed"
            reason = state.get("answer_status", "generation_failed")
        elif citation_validity.startswith("invalid"):
            status, reason = "partial", "invalid_citation"
        elif selection is None or not cited:
            status, reason = "insufficient", "insufficient_evidence"
        elif not assessment.get("sufficient") or verification.get("missing_evidence"):
            status, reason = "partial", "insufficient_evidence"
        elif verification.get("missing_supported"):
            status, reason = "partial", "answer_missing_supported_evidence"
        elif not verification.get("complete"):
            status, reason = "partial", "verification_incomplete"
        else:
            status, reason = "complete", "evidence_verified"
        return {"final_answer": resolved, "cited_ids": cited,
                "citation_validity": citation_validity, "status": status,
                "termination_reason": reason, "errors": errors,
                "trajectory": _event(state, "finalize", status=status, reason=reason,
                                      cited_ids=cited)}

    def run(self, question: str, strategy: RetrievalStrategy = "hybrid") -> dict:
        if not question.strip() or strategy not in {"vector", "hybrid"}:
            raise ValueError("A question and vector/hybrid strategy are required")
        started = perf_counter()
        initial: AgentState = {"question": question, "strategy": strategy,
            "started": started, "pending_queries": [], "searched_queries": [],
            "retrieval_batches": [], "seed_hits": [], "selection": None,
            "answer": "", "model_calls": [], "trajectory": [], "errors": [],
            "retrieval_rounds": 0, "tool_calls": 0, "answer_revisions": 0}
        try:
            result = self.graph.invoke(initial, {"recursion_limit": 40})
        except Exception as exc:
            return {"question": question, "strategy": strategy, "status": "failed",
                    "termination_reason": f"graph_error:{type(exc).__name__}",
                    "errors": [str(exc)], "answer": "", "cited_ids": [],
                    "citation_validity": "not_checked", "retrieval_rounds": 0,
                    "tool_calls": 0, "model_calls": [], "trajectory": [],
                    "seed_hits": [], "context_hits": [], "excluded": [],
                    "allocations": [], "context_tokens": None,
                    "latency_seconds": perf_counter() - started}
        selection = result.get("selection")
        return {"question": question, "strategy": strategy,
                "status": result["status"], "termination_reason": result["termination_reason"],
                "errors": result.get("errors", []),
                "answer": result.get("final_answer", ""),
                "raw_alias_answer": result.get("answer", ""),
                "alias_map": result.get("alias_map", {}),
                "cited_ids": result.get("cited_ids", []),
                "citation_validity": result.get("citation_validity", "not_checked"),
                "retrieval_rounds": result.get("retrieval_rounds", 0),
                "tool_calls": result.get("tool_calls", 0),
                "model_calls": result.get("model_calls", []),
                "trajectory": result.get("trajectory", []),
                "plan": result.get("plan", {}),
                "assessment": result.get("assessment", {}),
                "verification": result.get("verification", {}),
                "seed_hits": [asdict(hit) for hit in result.get("seed_hits", [])],
                "context_hits": [asdict(hit) for hit in selection.hits] if selection else [],
                "excluded": [asdict(item) for item in selection.excluded] if selection else [],
                "allocations": [asdict(item) for item in selection.allocations] if selection else [],
                "context_tokens": selection.context_tokens if selection else None,
                "latency_seconds": perf_counter() - started}
