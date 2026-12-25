"""Chat sessions with a hard size limit.

A session is a plain dict (it lives in gr.State and in the visitor's browser):

    {"id": str, "ts": int, "turns": [turn, ...], "carry": turn | None}
    turn = {"q": str, "a": str, "refs": [Candidate, ...], "summarized": int, "blocked": bool}

Two things are bounded here, both without an LLM call:
- the session: `usage` counts questions and estimated tokens and says when to warn and when to stop;
- the prompt: `build_memory` compresses any session into a fixed token budget, so a long chat never makes the
  model's input longer.
`carry` is the one turn a session may start from when the visitor continues a full chat in a new one.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass

CHARS_PER_TOKEN = 4      # a rough estimate, so it works for every model and backend
TURN_RESERVE = 470       # tokens one more full turn can take: a 200-character question and a 420-token answer
RECENT_TURNS = 2         # turns kept in (trimmed) prose in the memory; older ones become one line each
RECENT_ANSWER_TOKENS = 250
OLDER_TITLES = 2
CARRY_REFS = 3           # papers of the last answer that stay reachable for a follow-up
TITLE_CHARS = 90

_CITE = re.compile(r"\s*\[(\d+)\]")
_START_WITH = re.compile(r"\*\*Start with\*\*[^\n]*")


@dataclass(frozen=True)
class Limits:
    max_turns: int = 12
    max_tokens: int = 6000
    warn_at: float = 0.75
    memory_tokens: int = 900


@dataclass(frozen=True)
class Usage:
    turns: int
    tokens: int
    max_turns: int
    max_tokens: int
    left: int            # questions that still fit
    level: str           # "ok" | "warn" | "full"


def est_tokens(text: str) -> int:
    return -(-len(text or "") // CHARS_PER_TOKEN)


def new_session(carry: dict | None = None, now: float | None = None) -> dict:
    return {"id": uuid.uuid4().hex[:12], "ts": int(now if now is not None else time.time()), "turns": [],
            "carry": carry}


def as_session(value) -> dict:
    """The session in `value`, or a new one when it is missing or malformed."""
    if isinstance(value, dict) and isinstance(value.get("turns"), list) and value.get("id"):
        return value
    return new_session()


def add_turn(session: dict, question: str, answer: str, refs: list | None = None, summarized: int = 0,
             blocked: bool = False) -> dict:
    """A copy of the session with one more turn (the original is left alone: Gradio may still hold it)."""
    turn = {"q": question, "a": answer, "refs": list(refs or []), "summarized": int(summarized or 0),
            "blocked": bool(blocked)}
    return {**session, "turns": [*session["turns"], turn]}


def usage(session: dict, limits: Limits = Limits()) -> Usage:
    """Always recomputed from the content, never read from a stored count (saved chats come from the browser)."""
    turns = session["turns"]
    tokens = sum(est_tokens(t.get("q", "")) + est_tokens(t.get("a", "")) for t in turns)
    by_tokens = max(0, limits.max_tokens - tokens) // TURN_RESERVE
    left = max(0, min(limits.max_turns - len(turns), by_tokens))
    if left == 0:
        level = "full"
    elif left <= limits.max_turns - round(limits.max_turns * limits.warn_at):
        level = "warn"
    else:
        level = "ok"
    return Usage(len(turns), tokens, limits.max_turns, limits.max_tokens, left, level)


def answered(session: dict) -> list[dict]:
    """The turns that may inform later ones: a blocked prompt is shown to the visitor but never remembered."""
    carry = session.get("carry")
    turns = [carry] if isinstance(carry, dict) else []
    return [t for t in turns + session["turns"] if not t.get("blocked")]


def cited_numbers(turn: dict) -> list[int]:
    """The [n] of the references an answer cites, lowest first; its first references when it cites none."""
    count = len(turn.get("refs") or [])
    used = sorted({int(n) for n in _CITE.findall(turn.get("a", "")) if 1 <= int(n) <= count})
    return used or list(range(1, min(count, CARRY_REFS) + 1))


def cited(turn: dict) -> list[dict]:
    return [turn["refs"][n - 1] for n in cited_numbers(turn)]


def _trim(text: str, tokens: int) -> str:
    text = " ".join(text.split())
    limit = tokens * CHARS_PER_TOKEN
    return text if len(text) <= limit else text[:max(0, limit - 1)].rsplit(" ", 1)[0] + "…"


def _plain(answer: str) -> str:
    """The answer without its [n] markers (they number that answer's own sources, not the next one's) and without
    its closing reading tip, which means nothing once the marker is gone."""
    return _CITE.sub("", _START_WITH.sub("", answer)).replace("**", "")


def build_memory(session: dict, limits: Limits = Limits()) -> str:
    """The conversation so far in at most `limits.memory_tokens`: the last turns in prose, older ones as a line."""
    turns = answered(session)
    if not turns:
        return ""
    recent, older = turns[-RECENT_TURNS:], turns[:-RECENT_TURNS]
    budget = limits.memory_tokens
    lines: list[str] = []
    for t in reversed(recent):
        # numbered as the visitor sees them, so "the second one" means the same paper to the model
        titles = "; ".join(f"({n}) {_trim(str(t['refs'][n - 1].get('title', '')), TITLE_CHARS // CHARS_PER_TOKEN)}"
                           for n in cited_numbers(t)[:CARRY_REFS])
        text = (f"User: {_trim(t.get('q', ''), 60)}\n"
                f"Assistant: {_trim(_plain(t.get('a', '')), RECENT_ANSWER_TOKENS)}"
                + (f"\nPapers discussed: {titles}" if titles else ""))
        room = budget - 1
        if room <= 0:
            break
        if est_tokens(text) > room:
            text = text[:room * CHARS_PER_TOKEN]
        lines.insert(0, text)
        budget -= est_tokens(text) + 1  # + the line break
    for t in reversed(older):  # newest first, so the oldest turns are the ones that fall off
        titles = "; ".join(_trim(str(c.get("title", "")), TITLE_CHARS // CHARS_PER_TOKEN)
                           for c in cited(t)[:OLDER_TITLES])
        text = f"Earlier: {_trim(t.get('q', ''), 50)}" + (f" (papers: {titles})" if titles else "")
        if est_tokens(text) + 1 > budget:
            break
        lines.insert(0, text)
        budget -= est_tokens(text) + 1
    return "\n".join(lines)


def questions(session: dict) -> list[str]:
    return [t.get("q", "") for t in answered(session)]


def pinned_refs(session: dict) -> list[dict]:
    """The last answer's main papers, kept reachable so "how does the second one compare?" can find them."""
    turns = answered(session)
    return cited(turns[-1])[:CARRY_REFS] if turns else []


def carry_over(session: dict) -> dict | None:
    """What a new session may start from: the last answered question and its main papers, not the answer."""
    turns = answered(session)
    if not turns:
        return None
    return {"q": turns[-1].get("q", ""), "a": "", "refs": pinned_refs(session), "summarized": 0, "blocked": False}
