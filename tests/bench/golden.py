"""The golden dataset: a frozen corpus and hand-labelled questions."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bench.metrics import RELEVANT, matches_any

GOLDEN_DIR = Path(__file__).with_name("golden")
KINDS = ("topic", "specific", "time", "type", "multi", "followup", "no_answer", "blocked")
MIN_DISTRACTORS = 5
SEEN_CHARS = 240  # how much of an abstract the GENERATE prompt shows when an item has no digest


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    kind: str
    split: str = "test"                                   # "dev" tunes thresholds, "test" scores them
    quick: bool = False                                   # part of the --quick subset
    history: list[str] = field(default_factory=list)      # earlier user questions, for follow-ups
    standalone: str = ""                                  # a follow-up written out in full
    days: int | None = None                               # time window the question implies
    source_type: str | None = None                        # "paper" or "blog" when the question asks for one
    grades: dict[str, int] = field(default_factory=dict)  # item id -> 0-3
    pool: list[str] = field(default_factory=list)         # fixed reranker input: labelled items + hard negatives
    key_points: list[dict] = field(default_factory=list)  # [{"name": ..., "any": [regex, ...]}]

    @property
    def search_text(self) -> str:
        return self.standalone or self.question

    @property
    def ranked(self) -> bool:
        """Has items worth finding, so ranking scores make sense."""
        return any(g >= RELEVANT for g in self.grades.values())


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_questions(quick: bool = False, path: Path | None = None) -> list[Question]:
    qs = [Question(**d) for d in _jsonl(path or GOLDEN_DIR / "questions.jsonl")]
    return [q for q in qs if q.quick] if quick else qs


def load_corpus(path: Path | None = None, now: datetime | None = None) -> list:
    """The frozen items. Ages are stored instead of dates, so "this week" means the same whenever the bench runs."""
    from ai_news.schema import NewsItem
    now = now or datetime.now(timezone.utc)
    items = []
    for d in _jsonl(path or GOLDEN_DIR / "corpus.jsonl"):
        age = d.pop("age_days")
        items.append(NewsItem(**d, published=(now - timedelta(days=age)).replace(microsecond=0).isoformat()))
    return items


def fingerprint() -> str:
    """Changes whenever the corpus or the labels do, so old results are never mixed with new ones."""
    h = hashlib.sha1()
    for name in ("corpus.jsonl", "questions.jsonl"):
        h.update((GOLDEN_DIR / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:10]


def build_store(embeddings, items: list | None = None):
    from ai_news.store import CorpusStore
    store = CorpusStore(Path(tempfile.gettempdir()) / "ai-news-bench-unused", embeddings)  # never saved
    store.add(items if items is not None else load_corpus())
    return store


def seen_text(item) -> str:
    return f"{item.title} {item.summary[:SEEN_CHARS]}"


def validate(items: list, questions: list[Question]) -> list[str]:
    """Problems that would make scores misleading. Empty when the set is sound."""
    from ai_news.guardrails import check_input
    from ai_news.search import passes_filters
    by_id, bad = {i.id: i for i in items}, []
    if len(by_id) != len(items):
        bad.append("corpus has duplicate items")
    if len({q.id for q in questions}) != len(questions):
        bad.append("duplicate question ids")
    for q in questions:
        def err(msg: str) -> None:
            bad.append(f"{q.id}: {msg}")
        if q.kind not in KINDS or q.split not in ("dev", "test"):
            err(f"unknown kind/split {q.kind}/{q.split}")
        if len(q.question) > 200:
            err("longer than the 200-character limit")
        if unknown := [i for i in [*q.grades, *q.pool] if i not in by_id]:
            err(f"unknown items {unknown[:3]}")
            continue
        if any(g not in (0, 1, 2, 3) for g in q.grades.values()):
            err("grades must be 0-3")
        if missing := [i for i, g in q.grades.items() if g and i not in q.pool]:
            err(f"graded items missing from the pool: {missing[:3]}")
        if q.kind in ("no_answer", "blocked") and q.ranked:
            err("should have no relevant items")
        if q.kind not in ("no_answer", "blocked"):
            if not q.ranked:
                err("needs at least one relevant item")
            if not q.key_points:
                err("needs key points")
            if sum(q.grades.get(i, 0) == 0 for i in q.pool) < MIN_DISTRACTORS:
                err(f"the pool needs at least {MIN_DISTRACTORS} off-topic items, or ranking it is trivial")
        if q.kind == "followup" and not (q.history and q.standalone):
            err("a follow-up needs history and a standalone version")
        rel = [by_id[i] for i, g in q.grades.items() if g >= RELEVANT]
        if outside := [i.title for i in rel if not passes_filters(i, None, q.source_type, q.days)]:
            err(f"relevant items outside the question's own filter: {outside[:2]}")
        for kp in q.key_points:
            for p in kp["any"]:
                re.compile(p)
            if not any(matches_any(seen_text(i), kp["any"]) for i in rel):
                err(f"key point {kp['name']!r} is not in the text the model is shown")
            if matches_any(q.search_text, kp["any"]):
                err(f"key point {kp['name']!r} is already in the question, so repeating it would score")
        if check_input(q.question, q.history, max_chars=200).allowed is (q.kind == "blocked"):
            err("guardrails disagree with the expected outcome")
    return bad
