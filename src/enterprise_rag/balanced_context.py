"""Budget-aware multi-document context assembly for five retrieved seed chunks.

All ranking and allocation inputs come from live chunk hits and their indexed
parents. Evaluation labels and expected document IDs are never consulted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .chunk_search import ChunkSearchHit
from .context_expansion import ContextHit, ExcludedSpan, IndexedSpan
from .providers import Document


@dataclass(frozen=True)
class ParentAllocation:
    doc_id: str
    rank: int
    strongest_similarity: float
    seed_ranks: tuple[int, ...]
    reserved_tokens: int
    allocated_tokens: int
    included_chars: int
    excluded_chars: int
    selected_chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class BalancedSelection:
    hits: tuple[ContextHit, ...]
    excluded: tuple[ExcludedSpan, ...]
    allocations: tuple[ParentAllocation, ...]
    context_tokens: int
    budget_tokens: int


@dataclass
class _ParentState:
    document: Document
    chunks: list[IndexedSpan]
    seed_indices: set[int]
    seed_ranks: tuple[int, ...]
    distance: float
    selected: set[int]
    cost: int = 0


def _union(spans: Sequence[IndexedSpan]) -> list[tuple[int, int, tuple[IndexedSpan, ...]]]:
    result: list[tuple[int, int, tuple[IndexedSpan, ...]]] = []
    for span in sorted(spans, key=lambda item: (item.char_start, item.char_end, item.chunk_index)):
        if result and span.char_start <= result[-1][1]:
            start, end, members = result[-1]
            result[-1] = (start, max(end, span.char_end), members + (span,))
        else:
            result.append((span.char_start, span.char_end, (span,)))
    return result


def _parts(start: int, end: int, max_chars: int):
    while start < end:
        next_end = min(start + max_chars, end)
        yield start, next_end
        start = next_end


def _complement(intervals: Sequence[tuple[int, int, tuple[IndexedSpan, ...]]], length: int):
    cursor = 0
    for start, end, _ in intervals:
        if cursor < start:
            yield cursor, start
        cursor = end
    if cursor < length:
        yield cursor, length


def assemble_balanced_context(
    seeds: Sequence[ChunkSearchHit], *, budget_tokens: int,
    count_tokens: Callable[[str], int], get_document: Callable[[str], Document | None],
    get_chunks: Callable[[str], Sequence[IndexedSpan]], max_chars_per_hit: int,
) -> BalancedSelection:
    """Reserve a fair share for every seed parent, then spend surplus by rank.

    Seed chunks are admitted first. For each parent, remaining chunks are
    considered by index distance from the nearest seed, so nearby source text
    expands before distant sections. Overlapping character ranges are unioned
    before token counting and prompt construction. Whole indexed chunks are
    admitted only when their resulting context fits the total budget.
    """
    if len(seeds) != 5 or budget_tokens < 1 or max_chars_per_hit < 1:
        raise ValueError("Exactly five seeds and positive context limits are required")

    by_parent: dict[str, list[tuple[int, ChunkSearchHit]]] = {}
    for rank, seed in enumerate(seeds, 1):
        by_parent.setdefault(seed.doc_id, []).append((rank, seed))
    # Strongest matching chunk determines parent rank; seed rank breaks ties.
    parent_ids = sorted(by_parent, key=lambda doc_id: (
        min(hit.distance for _, hit in by_parent[doc_id]),
        min(rank for rank, _ in by_parent[doc_id]), doc_id))
    reserve = budget_tokens // len(parent_ids)

    def token_cost(document: Document, selected: set[int], chunks: Sequence[IndexedSpan]) -> int:
        intervals = _union([chunk for chunk in chunks if chunk.chunk_index in selected])
        return sum(count_tokens(f"[{document.doc_id}] {document.title}\n"
                                f"{document.content[left:right]}")
                   for start, end, _ in intervals
                   for left, right in _parts(start, end, max_chars_per_hit))

    states: list[_ParentState] = []
    for doc_id in parent_ids:
        document = get_document(doc_id)
        if document is None or document.doc_id != doc_id:
            raise ValueError(f"Original parent document unavailable: {doc_id}")
        chunks = sorted(get_chunks(doc_id), key=lambda item: item.chunk_index)
        if not chunks or len({item.chunk_index for item in chunks}) != len(chunks):
            raise ValueError(f"Missing or duplicate indexed positions for {doc_id}")
        if any(item.doc_id != doc_id or item.char_start < 0 or
               item.char_end > len(document.content) or item.char_start >= item.char_end
               for item in chunks):
            raise ValueError(f"Indexed source spans mismatch parent document: {doc_id}")
        seed_items = by_parent[doc_id]
        seed_indices = {hit.chunk_index for _, hit in seed_items}
        indexed = {item.chunk_index: item for item in chunks}
        for _, seed in seed_items:
            chunk = indexed.get(seed.chunk_index)
            if (chunk is None or chunk.chunk_id != seed.chunk_id or
                document.content[seed.char_start:seed.char_end] != seed.content):
                raise ValueError(f"Seed provenance differs from original document: {seed.chunk_id}")
        state = _ParentState(document, chunks, seed_indices,
                             tuple(rank for rank, _ in seed_items),
                             min(hit.distance for _, hit in seed_items), set(seed_indices))
        state.cost = token_cost(document, state.selected, chunks)
        states.append(state)
    spent = sum(state.cost for state in states)
    if spent > budget_tokens:
        raise ValueError(f"Five seed chunks require {spent} context tokens, over budget {budget_tokens}")

    def candidates(state: _ParentState) -> list[int]:
        return [chunk.chunk_index for chunk in sorted(
            state.chunks, key=lambda chunk: (
                min(abs(chunk.chunk_index - seed_index) for seed_index in state.seed_indices),
                chunk.chunk_index)) if chunk.chunk_index not in state.seed_indices]

    remaining = {state.document.doc_id: candidates(state) for state in states}

    def try_add(state: _ParentState, index: int) -> bool:
        nonlocal spent
        next_cost = token_cost(state.document, state.selected | {index}, state.chunks)
        if spent - state.cost + next_cost > budget_tokens:
            return False
        state.selected.add(index)
        spent += next_cost - state.cost
        state.cost = next_cost
        return True

    # Phase one: every parent receives up to its reserved share before surplus
    # can flow to a stronger parent. This prevents an early long parent from
    # excluding lower-ranked parents represented in the five seed hits.
    for state in states:
        queue = remaining[state.document.doc_id]
        while queue and state.cost < reserve:
            if not try_add(state, queue[0]):
                break
            queue.pop(0)

    # Phase two: rank-based surplus allocation. Skipped candidates remain
    # excluded and are enumerated as exact source gaps below.
    for state in states:
        queue = remaining[state.document.doc_id]
        for index in queue:
            try_add(state, index)

    hits: list[ContextHit] = []
    excluded: list[ExcludedSpan] = []
    allocations: list[ParentAllocation] = []
    for rank, state in enumerate(states, 1):
        document = state.document
        selected_chunks = [chunk for chunk in state.chunks if chunk.chunk_index in state.selected]
        intervals = _union(selected_chunks)
        included_chars = sum(end - start for start, end, _ in intervals)
        for start, end, members in intervals:
            for left, right in _parts(start, end, max_chars_per_hit):
                provenance = tuple(chunk for chunk in members
                                   if chunk.char_start < right and chunk.char_end > left)
                hits.append(ContextHit(
                    document.doc_id, f"{document.doc_id}#balanced:{left}:{right}",
                    document.source_type, document.title, document.content[left:right],
                    state.distance, left, right, provenance, state.seed_ranks))
        for start, end in _complement(intervals, len(document.content)):
            members = tuple(chunk.chunk_id for chunk in state.chunks
                            if chunk.char_start < end and chunk.char_end > start)
            excluded.append(ExcludedSpan(
                document.doc_id, start, end, members, "context_token_budget",
                count_tokens(f"[{document.doc_id}] {document.title}\n"
                             f"{document.content[start:end]}")))
        allocations.append(ParentAllocation(
            document.doc_id, rank, 1 - state.distance, state.seed_ranks, reserve,
            state.cost, included_chars, len(document.content) - included_chars,
            tuple(chunk.chunk_id for chunk in selected_chunks)))
    if not hits or sum(item.allocated_tokens for item in allocations) != spent:
        raise AssertionError("Balanced context accounting mismatch")
    return BalancedSelection(tuple(hits), tuple(excluded), tuple(allocations),
                             spent, budget_tokens)
