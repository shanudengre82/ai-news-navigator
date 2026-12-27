"""The Ask tab's past chats: kept in the visitor's own browser (gr.BrowserState), grouped by day, week and month in
their local time. Each entry stores a whole chat with a compact copy of its references, so it comes back instantly
without running the model again, and can be continued while it has room."""

from __future__ import annotations

import html
import json
import time
from datetime import date, datetime, timedelta, timezone

from ai_news.guardrails import unfit_to_remember

MAX_ENTRIES = 40        # oldest chats drop off after this many...
MAX_BYTES = 2_500_000   # ...or this much JSON: well under the browser's ~5 MB per site once encrypted
MAX_REFS = 30           # references kept per answer
REF_SUMMARY_CHARS = 300
REF_KEYS = ("id", "title", "url", "source", "source_type", "published", "upvotes", "relevance", "score", "digest",
            "weak")


def _compact_refs(refs: list) -> list[dict]:
    keep = []
    for c in refs[:MAX_REFS]:
        r = {k: c[k] for k in REF_KEYS if k in c}
        r["summary"] = "" if c.get("digest") else (c.get("summary") or "")[:REF_SUMMARY_CHARS]
        keep.append(r)
    return keep


def _compact_turn(t: dict) -> dict:
    return {"q": t["q"], "a": t["a"], "refs": _compact_refs(t.get("refs") or []),
            "summarized": t.get("summarized", 0), "blocked": bool(t.get("blocked"))}


def make_entry(session: dict, now: float | None = None) -> dict:
    """A saved chat, titled by its first question."""
    turns = [_compact_turn(t) for t in session["turns"]]
    return {"id": session["id"], "ts": int(now if now is not None else time.time()),
            "q": " ".join(turns[0]["q"].split()), "turns": turns,
            "carry": _compact_turn(session["carry"]) if session.get("carry") else None}


def add_entry(history: list | None, entry: dict) -> list:
    """Newest first; a chat that goes on replaces its own older copy."""
    kept, size = [entry], len(json.dumps(entry))
    for e in history or []:
        if not isinstance(e, dict) or e.get("id") == entry["id"]:
            continue
        size += len(json.dumps(e))
        if len(kept) >= MAX_ENTRIES or size > MAX_BYTES:
            break
        kept.append(e)
    return kept


def local_dt(ts: float, tz_offset_min: int) -> datetime:
    """`tz_offset_min` is the browser's getTimezoneOffset(): minutes to add to local time to get UTC."""
    return datetime.fromtimestamp(ts, timezone.utc) - timedelta(minutes=tz_offset_min or 0)


def group_label(d: date, today: date) -> tuple[str, bool]:
    """The group a local date falls in, and whether that group starts open."""
    if d >= today:
        return "Today", True
    if d == today - timedelta(days=1):
        return "Yesterday", True
    monday = today - timedelta(days=today.weekday())
    if d >= monday:
        return d.strftime("%A"), True
    if d >= monday - timedelta(days=7):
        return "Last week", False
    if (d.year, d.month) == (today.year, today.month):
        return f"Earlier in {d.strftime('%B')}", False
    if d.year >= today.year - 1:
        return d.strftime("%B %Y"), False
    return str(d.year), False


def group_entries(history: list | None, now: float | None = None, tz_offset_min: int = 0) -> list[tuple]:
    """[(label, open, entries)] newest group first, entries newest first."""
    now = now if now is not None else time.time()
    today = local_dt(now, tz_offset_min).date()
    groups: dict[str, tuple[bool, list]] = {}
    for e in sorted((e for e in history or [] if isinstance(e, dict) and "ts" in e), key=lambda e: -e["ts"]):
        label, is_open = group_label(local_dt(e["ts"], tz_offset_min).date(), today)
        groups.setdefault(label, (is_open, []))[1].append(e)
    return [(label, is_open, entries) for label, (is_open, entries) in groups.items()]


def when(e: dict, label: str, tz_offset_min: int, this_year: int) -> str:
    """Time of day for today and yesterday, else the date (with the year when it is not this year)."""
    dt = local_dt(e["ts"], tz_offset_min)
    if label in ("Today", "Yesterday"):
        return dt.strftime("%H:%M")
    return dt.strftime("%-d %b") if dt.year == this_year else dt.strftime("%-d %b %Y")


def _length(e: dict) -> str:
    n = len(e.get("turns") or [])
    return f"{n} questions, " if n > 1 else ""


HISTORY_EMPTY = '<p class="nv-hist-empty">Your chats appear here. You can reopen them in this browser only.</p>'


def history_html(history: list | None, now: float | None = None, tz_offset_min: int = 0,
                 active: str | None = None) -> str:
    now = now if now is not None else time.time()
    groups = group_entries(history, now, tz_offset_min)
    this_year = local_dt(now, tz_offset_min).year
    if not groups:
        return f'<nav class="nv-hist" aria-label="Past chats">{HISTORY_EMPTY}</nav>'
    parts = []
    for label, is_open, entries in groups:
        items = "".join(
            f'<li><button type="button" class="nv-hist-q{" on" if e.get("id") == active else ""}" '
            f'data-nv-entry="{html.escape(str(e.get("id", "")))}"'
            f'{" aria-current=true" if e.get("id") == active else ""}>'
            f'<span class="q">{html.escape(e.get("q", ""))}</span>'
            f'<span class="t">{_length(e)}{when(e, label, tz_offset_min, this_year)}</span></button></li>' for e in entries)
        count = "" if is_open else f' <span class="n">{len(entries)}</span>'
        parts.append(f'<details{" open" if is_open else ""}><summary>{html.escape(label)}{count}</summary>'
                     f'<ul>{items}</ul></details>')
    return f'<nav class="nv-hist" aria-label="Past chats">{"".join(parts)}</nav>'


def find(history: list | None, entry_id: str) -> dict | None:
    return next((e for e in history or [] if isinstance(e, dict) and e.get("id") == entry_id), None)


def _restored_turn(t: dict) -> dict:
    refs = [c for c in t.get("refs") or [] if isinstance(c, dict) and all(c.get(k) for k in
                                                                          ("title", "url", "source", "published"))]
    q = str(t.get("q", ""))
    return {"q": q, "a": str(t.get("a", "")), "refs": refs[:MAX_REFS],
            "summarized": min(int(t.get("summarized") or 0), len(refs)),
            "blocked": bool(t.get("blocked")) or unfit_to_remember(q)}


def restore(entry: dict) -> dict:
    """The session of a saved chat. It comes from the visitor's browser, so it is marked `restored` and its prompts
    are screened again: one that would be blocked today is shown but never reaches the model.
    Entries saved before chats existed hold a single question ("q", "answer", "refs")."""
    turns = entry.get("turns")
    if not isinstance(turns, list):
        turns = [{"q": entry.get("q", ""), "a": entry.get("answer", ""), "refs": entry.get("refs"),
                  "summarized": entry.get("summarized", 0)}]
    carry = entry.get("carry")
    return {"id": str(entry.get("id")), "ts": int(entry.get("ts") or 0), "restored": True,
            "turns": [_restored_turn(t) for t in turns if isinstance(t, dict)],
            "carry": _restored_turn(carry) if isinstance(carry, dict) else None}
