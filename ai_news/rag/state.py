"""LangGraph state for the research assistant."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class Candidate(TypedDict, total=False):
    id: str
    title: str
    url: str
    source: str
    source_type: str
    published: str
    summary: str
    upvotes: int
    score: float
    relevance: float            # the cross-encoder's probability that the item is relevant (0-1)
    digest: str                 # the LLM's short summary of the item, for the items it reviewed
    weak: bool                  # a low match, listed only to reach MIN_RESULTS
    rejected: bool              # the LLM judged it off-topic


class GraphState(TypedDict, total=False):
    question: str
    history: list[str]          # previous user questions, for follow-ups
    memory: str                 # the conversation so far, compressed to a fixed budget (session.build_memory)
    pinned: list[Candidate]     # the previous answer's main papers, reachable for a follow-up
    session_info: dict          # {"id", "turn", "max_turns", "memory_tokens"} for the checks and the trace
    standalone: str             # the question rewritten to stand alone, for follow-ups
    filters: dict               # UI filters: sources, source_type, days
    intent: str
    queries: list[str]
    source_type: str | None
    days: int | None
    candidates: list[Candidate]  # the retrieval pool of the latest retrieve / live search
    matches: list[Candidate]     # everything the reranker kept, across rewrites, best first
    ranked: list[Candidate]      # the best-scored items of every pool, kept or not (to pad the results)
    verdicts: dict               # id -> {"relevant": bool, "digest": str} for items the LLM reviewed
    relevant: list[Candidate]
    retries: int
    live_searched: bool
    answer: str
    references: list[Candidate]
    summarized: int             # how many of the references the summary was written from
    pool_size: int              # candidates scored by the reranker (for retrieval metrics)
    rerank_kept: int            # candidates kept above MIN_RELEVANCE (for retrieval metrics)
    guardrail_blocked: bool     # True when input_guardrail short-circuits the graph
    guardrail_reason: str | None
    guardrail_flags: list[str]
    guardrail_checks: list[dict]  # per-rule verdicts (id, name, pillar, stage, status, detail)
    pii_findings: list[dict]    # entity_type + count only (never raw PII)
    docs_sanitized: int         # count of retrieved documents neutralized for indirect injection
    output_guardrail: dict      # citation validity, URL check, output PII metadata
    trace: Annotated[list[str], operator.add]
