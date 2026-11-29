"""Read-only context expansion over an existing chunk index and document store.

The seed search remains the V5 cosine top-five search. This module never uses
evaluation labels and never writes to PostgreSQL or Blob storage. Context
spans retain source offsets and indexed chunk provenance for auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from .chunk_search import ChunkSearchHit
from .providers import Document, SearchHit


@dataclass(frozen=True)
class IndexedSpan:
    doc_id: str
    chunk_id: str
    chunk_index: int
    token_start: int
    token_end: int
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ContextHit(SearchHit):
    char_start: int
    char_end: int
    indexed_spans: tuple[IndexedSpan, ...]
    seed_ranks: tuple[int, ...]


@dataclass(frozen=True)
class ExcludedSpan:
    doc_id: str
    char_start: int
    char_end: int
    indexed_chunk_ids: tuple[str, ...]
    reason: str
    estimated_context_tokens: int


@dataclass(frozen=True)
class ContextSelection:
    hits: tuple[SearchHit, ...]
    excluded: tuple[ExcludedSpan, ...]
    context_tokens: int
    budget_tokens: int


def _merge_intervals(spans: Sequence[IndexedSpan]) -> list[tuple[int, int, tuple[IndexedSpan, ...]]]:
    """Union overlapping source ranges; never duplicate overlap text."""
    ordered = sorted(spans, key=lambda item: (item.char_start, item.char_end, item.chunk_index))
    merged: list[tuple[int, int, tuple[IndexedSpan, ...]]] = []
    for span in ordered:
        if merged and span.char_start <= merged[-1][1]:
            start, end, members = merged[-1]
            merged[-1] = (start, max(end, span.char_end), members + (span,))
        else:
            merged.append((span.char_start, span.char_end, (span,)))
    return merged


def _partition(start: int, end: int, max_chars: int):
    while start < end:
        next_end = min(end, start + max_chars)
        yield start, next_end
        start = next_end


def _indexed(hit: ChunkSearchHit) -> IndexedSpan:
    return IndexedSpan(hit.doc_id, hit.chunk_id, hit.chunk_index, hit.token_start,
                       hit.token_end, hit.char_start, hit.char_end)


def expand_context(
    seeds: Sequence[ChunkSearchHit], *, strategy: str, budget_tokens: int,
    count_tokens: Callable[[str], int], get_document: Callable[[str], Document | None],
    get_chunks: Callable[[str], Sequence[IndexedSpan]], max_chars_per_hit: int,
) -> ContextSelection:
    """Build prompt-ready spans from seeds, neighbors, or unique parent documents.

    `strategy` is control, neighbor1, neighbor2, or parent. Candidate parent
    order follows first seed rank; spans within each parent follow source order.
    Whole spans are admitted or excluded to keep evidence boundaries explicit.
    """
    if strategy not in {"control", "neighbor1", "neighbor2", "parent"}:
        raise ValueError(f"Unknown context strategy: {strategy}")
    if budget_tokens < 1 or max_chars_per_hit < 1:
        raise ValueError("Positive context budget and per-hit character cap required")
    if not seeds:
        raise ValueError("Five seed chunks are required")

    def tokens(doc_id: str, title: str, content: str) -> int:
        return count_tokens(f"[{doc_id}] {title}\n{content}")

    if strategy == "control":
        cost = sum(tokens(hit.doc_id, hit.title, hit.content) for hit in seeds)
        if any(len(hit.content) > max_chars_per_hit for hit in seeds):
            raise ValueError("Control chunk exceeds answer-model per-hit character cap")
        if cost > budget_tokens:
            raise ValueError("V5 control does not fit context budget; raising budget is required")
        return ContextSelection(tuple(seeds), (), cost, budget_tokens)

    ordered_parents = list(dict.fromkeys(hit.doc_id for hit in seeds))
    seed_ranks = {doc_id: tuple(i for i, hit in enumerate(seeds, 1) if hit.doc_id == doc_id)
                  for doc_id in ordered_parents}
    best_distance = {doc_id: min(hit.distance for hit in seeds if hit.doc_id == doc_id)
                     for doc_id in ordered_parents}
    chosen: list[ContextHit] = []
    excluded: list[ExcludedSpan] = []
    spent = 0
    radius = {"neighbor1": 1, "neighbor2": 2}.get(strategy)

    for doc_id in ordered_parents:
        doc = get_document(doc_id)
        if doc is None or doc.doc_id != doc_id:
            raise ValueError(f"Original document absent from storage: {doc_id}")
        chunks = sorted(get_chunks(doc_id), key=lambda chunk: chunk.chunk_index)
        if not chunks or any(chunk.doc_id != doc_id for chunk in chunks):
            raise ValueError(f"Indexed chunk positions absent for {doc_id}")
        by_index = {chunk.chunk_index: chunk for chunk in chunks}
        if len(by_index) != len(chunks):
            raise ValueError(f"Duplicate chunk position for {doc_id}")
        if strategy == "parent":
            intervals = [(0, len(doc.content), tuple(chunks))]
        else:
            indices = {index for seed in seeds if seed.doc_id == doc_id
                       for index in range(seed.chunk_index - radius, seed.chunk_index + radius + 1)
                       if index in by_index}
            intervals = _merge_intervals([by_index[index] for index in sorted(indices)])
        for start, end, members in intervals:
            if start < 0 or end > len(doc.content) or start >= end:
                raise ValueError(f"Invalid source offsets for {doc_id}: {start}:{end}")
            for part_start, part_end in _partition(start, end, max_chars_per_hit):
                part_members = tuple(chunk for chunk in members
                                     if chunk.char_start < part_end and chunk.char_end > part_start)
                content = doc.content[part_start:part_end]
                cost = tokens(doc_id, doc.title, content)
                if spent + cost > budget_tokens:
                    excluded.append(ExcludedSpan(doc_id, part_start, part_end,
                                                 tuple(chunk.chunk_id for chunk in part_members),
                                                 "context_token_budget", cost))
                    continue
                chosen.append(ContextHit(doc_id, f"{doc_id}#context:{part_start}:{part_end}",
                                         doc.source_type, doc.title, content,
                                         best_distance[doc_id], part_start, part_end,
                                         part_members, seed_ranks[doc_id]))
                spent += cost
    if not chosen:
        raise ValueError("Context budget excluded all retrieved evidence")
    return ContextSelection(tuple(chosen), tuple(excluded), spent, budget_tokens)
