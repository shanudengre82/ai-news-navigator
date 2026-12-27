"""What the chat shows: the messages, the "questions left" meter, and the focus the research map follows.

Pure functions from a session (see session.py) to Gradio messages or HTML, so they can be tested without a page.
"""

from __future__ import annotations

import html
import json
import re

from ai_news.session import Usage, answered, cited
from ai_news.users import Standing

WORKING = "Reading your question…"
_CITE = re.compile(r"\[(\d+)\](?!\()")


def link_citations(answer: str, turn: int, n_refs: int) -> str:
    """Turn each [n] into a link the page catches (CITE_JS) to show that paper on the map."""
    def link(m: re.Match[str]) -> str:
        n = int(m.group(1))
        return f"[\\[{n}\\]](#nv-cite-{turn}-{n})" if 1 <= n <= n_refs else m.group(0)
    return _CITE.sub(link, answer)


def _user(text: str) -> dict:
    return {"role": "user", "content": html.escape(text, quote=False)}


def carry_message(carry: dict) -> str:
    titles = "\n".join(f"- {html.escape(str(c.get('title', '')), quote=False)}" for c in carry.get("refs") or [])
    return (f"Continuing from your last chat: *{html.escape(carry.get('q', ''), quote=False)}*"
            + (f"\n\nThese papers are still at hand:\n\n{titles}" if titles else "") + "\n\nAsk a follow-up.")


def messages(session: dict, pending: str | None = None, reply: str = "") -> list[dict]:
    """The transcript, plus the question being worked on and what to show under it."""
    out: list[dict] = []
    if session.get("carry"):
        out.append({"role": "assistant", "content": carry_message(session["carry"])})
    for i, t in enumerate(session["turns"], 1):
        out += [_user(t["q"]), {"role": "assistant", "content": link_citations(t["a"], i, len(t.get("refs") or []))}]
    if pending is not None:
        out += [_user(pending), {"role": "assistant", "content": reply}]
    return out


def turn_of_message(session: dict, index: int) -> int:
    """The 1-based turn a chat message belongs to (0: the carried-over note)."""
    index -= 1 if session.get("carry") else 0
    return index // 2 + 1 if 0 <= index < 2 * len(session["turns"]) else 0


def last_answered(session: dict) -> int:
    """The 1-based number of the latest turn with references, or 0."""
    return next((i for i in range(len(session["turns"]), 0, -1) if session["turns"][i - 1].get("refs")), 0)


def results_of(session: dict, turn: int) -> dict:
    """The reference list's state for one turn."""
    if not 1 <= turn <= len(session["turns"]):
        return {}
    t = session["turns"][turn - 1]
    return {"refs": t.get("refs") or [], "summarized": t.get("summarized", 0), "q": t["q"], "turn": turn}


def _questions(n: int) -> str:
    return f"{n} question{'s' if n != 1 else ''}"


def meter_html(u: Usage) -> str:
    """How much of the session is used: quiet at first, a warning near the end."""
    pct = round(100 * (1 - u.left / max(1, u.turns + u.left)))
    if u.level == "full":
        text = "This chat is full."
    elif u.level == "warn":
        text = f"This chat is getting long. {_questions(u.left)} left, then you'll need a new one."
    elif u.turns:
        text = f"{u.turns} of {u.turns + u.left} questions used"
    else:
        text = f"Up to {u.left} questions per chat"
    return (f'<div class="nv-meter {u.level}" role="status"><span class="txt">{text}</span>'
            f'<span class="rail" aria-hidden="true"><i style="width:{pct}%"></i></span></div>')


def full_html(can_continue: bool) -> str:
    more = (" Continue to bring your last question and its main papers along, or start fresh." if can_continue
            else " Start a new one to keep going.")
    return ('<p class="nv-full"><strong>This chat has reached its limit.</strong> Long chats make answers slower and '
            f'less focused.{more} You can still read this one here.</p>')


def gate_html(signed_in: bool, standing: Standing | None) -> str:
    """Above the input: how to start for a signed-out visitor, a reminder after a warning, or why it is closed."""
    if not signed_in:
        return ('<div class="nv-gate closed" role="status"><p><strong>Sign in with Hugging Face to ask.</strong> Use the '
                'button at the top of the page. Your username and your questions (personal data masked) are recorded, '
                'and only the owner of this app can see them.</p></div>')
    if standing is None or not standing.warnings:
        return ""
    if standing.blocked:
        return ('<div class="nv-gate closed" role="status"><p><strong>You can no longer send messages.</strong> This '
                'account was blocked for repeated attempts to break or misuse the assistant. If you think this is a '
                'mistake, contact the owner of this app.</p></div>')
    left = standing.limit - standing.warnings
    return (f'<div class="nv-gate" role="status"><p><strong>Warning {standing.warnings} of {standing.limit}.</strong> '
            f'After {left} more, you won\'t be able to send messages.</p></div>')


def focus_payload(session: dict, locate, active: int | None = None) -> dict:
    """Which papers each turn put on the map. `locate(refs)` says where each one is; `active` is the turn to light
    (default: the latest one with references). Turn 0 holds the papers carried over from an earlier chat."""
    turns = []
    if session.get("carry"):
        turns.append((0, session["carry"]))
    turns += [(i, t) for i, t in enumerate(session["turns"], 1) if t.get("refs") and not t.get("blocked")]
    out = []
    for i, t in turns:
        named = {id(c) for c in cited(t)}
        shown = [(n, c) for n, c in enumerate(t["refs"], 1) if not c.get("weak") or id(c) in named]
        places = locate([c for _, c in shown])
        out.append({"turn": i, "refs": [{"n": n, **p} for (n, _), p in zip(shown, places) if p]})
    return {"session": session["id"], "active": active or last_answered(session), "turns": out}


def focus_html(payload: dict) -> str:
    data = html.escape(json.dumps(payload, separators=(",", ":")))
    return f'<textarea class="nv-map-focus" hidden aria-hidden="true">{data}</textarea>'


def can_continue(session: dict) -> bool:
    return bool(answered(session))
