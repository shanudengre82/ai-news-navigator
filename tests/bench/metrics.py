"""Scoring functions. Relevance grades: 0 off-topic, 1 loosely related, 2 relevant, 3 exactly what was asked."""

from __future__ import annotations

import math
import re
from typing import Iterable, Sequence

import numpy as np

RELEVANT = 2  # grades at or above this count as relevant


def _dcg(grades: Iterable[int]) -> float:
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg(ranked: Sequence[str], grades: dict[str, int], k: int = 10) -> float:
    """1.0 when the best-graded items come first, in order. Unlabelled items count as grade 0."""
    ideal = _dcg(sorted(grades.values(), reverse=True)[:k])
    return _dcg(grades.get(i, 0) for i in ranked[:k]) / ideal if ideal else 0.0


def recall(ranked: Sequence[str], grades: dict[str, int], k: int) -> float:
    """Share of the relevant items found in the top k (out of k, when more than k are relevant)."""
    rel = {i for i, g in grades.items() if g >= RELEVANT}
    return len(rel.intersection(ranked[:k])) / min(len(rel), k) if rel else 0.0


def precision(ranked: Sequence[str], grades: dict[str, int], k: int) -> float:
    top = ranked[:k]
    return sum(grades.get(i, 0) >= RELEVANT for i in top) / len(top) if top else 0.0


def mrr(ranked: Sequence[str], grades: dict[str, int]) -> float:
    return next((1 / (n + 1) for n, i in enumerate(ranked) if grades.get(i, 0) >= RELEVANT), 0.0)


def judge_accuracy(verdicts: dict[str, bool], grades: dict[str, int]) -> float | None:
    """How often the LLM's keep/drop verdict matches the labels. Grade 1 is a fair call either way, so it is
    skipped; an item the LLM never answered for counts as wrong."""
    clear = {i: g >= RELEVANT for i, g in grades.items() if g != 1}
    return sum(verdicts.get(i) is want for i, want in clear.items()) / len(clear) if clear else None


def matches_any(text: str, patterns: Iterable[str]) -> bool:
    return any(re.search(p, text, re.I) for p in patterns)


def key_point_recall(answer: str, key_points: Sequence[dict]) -> float | None:
    """Share of the expected points the answer mentions. Each point lists alternative regular expressions."""
    return sum(matches_any(answer, kp["any"]) for kp in key_points) / len(key_points) if key_points else None


_GAP = (r"\b(?:no|none|neither|not|cannot|can't|don't|doesn't|do not|does not|isn't|aren't|without)\b[^.]{0,80}"
        r"\b(?:sources?|results?|information|papers?|address|cover|discuss|mention|specific|directly|relevant|provided|answer)\b",
        r"\b(?:sources?|results?)\b[^.]{0,60}\b(?:unrelated|lack|irrelevant|off-topic)\b")


def admits_gap(answer: str) -> bool:
    """For questions the corpus can't answer: does the answer say so instead of making something up?"""
    return matches_any(answer, _GAP)


def is_plain_prose(answer: str) -> bool:
    """The GENERATE prompt asks for 1-2 short paragraphs without headings or lists (plus the closing line)."""
    if not answer.strip() or re.search(r"^\s*(?:#{1,6}\s|[-*•]\s|\d+[.)]\s)", answer, re.M):
        return False
    return len([p for p in re.split(r"\n\s*\n", answer.strip()) if p.strip()]) <= 3


def bootstrap_diff(cand: dict[str, float], base: dict[str, float], n: int = 4000, seed: int = 7
                   ) -> tuple[float, float, float, int] | None:
    """Mean difference (candidate - baseline) over shared questions with a 95% interval, resampling questions."""
    shared = sorted(set(cand) & set(base))
    if len(shared) < 2:
        return None
    d = np.array([cand[q] - base[q] for q in shared])
    means = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), len(shared)


def calibrate(scored: Sequence[tuple[float, int]], keep_recall: float = 0.95, skip_precision: float = 0.9
              ) -> dict[str, float | None]:
    """Thresholds for a reranker's 0-1 scores, from (score, grade) pairs:
    - min_relevance: the highest cut-off that still keeps `keep_recall` of the relevant items
    - grade_skip: the lowest cut-off above which `skip_precision` of items are relevant (None if there is none)"""
    rel = sorted((s for s, g in scored if g >= RELEVANT), reverse=True)
    if not rel:
        return {"min_relevance": None, "grade_skip": None}
    keep = rel[math.ceil(keep_recall * len(rel)) - 1]
    skip, hits = None, 0
    ordered = sorted(scored, key=lambda p: -p[0])
    for n, (s, g) in enumerate(ordered, 1):
        hits += g >= RELEVANT
        tied = n < len(ordered) and ordered[n][0] == s
        if n >= 10 and not tied and hits / n >= skip_precision:  # fewer than 10 items is too thin to trust
            skip = s
    return {"min_relevance": keep, "grade_skip": skip}


def threshold_quality(scored: Sequence[tuple[float, int]], cut: float) -> tuple[float, float]:
    """(recall of relevant items, precision) when keeping scores >= cut."""
    kept = [g for s, g in scored if s >= cut]
    n_rel = sum(g >= RELEVANT for _, g in scored)
    hits = sum(g >= RELEVANT for g in kept)
    return (hits / n_rel if n_rel else 0.0), (hits / len(kept) if kept else 0.0)
