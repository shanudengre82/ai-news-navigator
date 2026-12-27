"""Research-assistant plumbing shared by app.py and the tests.

`run_events` runs inside the ZeroGPU worker (a forked process), so it only yields plain, picklable
dicts and never raises: ZeroGPU reports a worker exception to the UI as just its class name, so we
catch it here and send the real message back as an event instead.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Iterator

from ai_news.chat_view import WORKING
from ai_news.observability import RagTracer, build_guardrail_report
from ai_news.session import Limits, add_turn
from ai_news.store import CorpusStore
from ai_news.users import Standing
from ai_news.ui import (REF_PAGE, STEP_LABEL, STEP_NOTE, answer_md, chat_screen, references_html, sieve_html)

log = logging.getLogger(__name__)

def message_text(content: Any) -> str:
    """Plain text of a Gradio chat message's content (Gradio 6 may send a list of content blocks)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    if isinstance(content, (list, tuple)):
        return " ".join(t for t in (message_text(c) for c in content) if t)
    return str(content)


COUNT_FIELD = {"retrieve": "candidates", "rerank": "matches", "live_search": "candidates",
               "grade_documents": "relevant", "rewrite_query": "queries", "generate": "references"}


def step_of(node: str, delta: dict) -> dict:
    field = COUNT_FIELD.get(node)
    step = {"node": node, "count": len(delta.get(field) or []) if field else None}
    if delta.get("summarized"):
        step["summarized"] = delta["summarized"]
    return step


def run_events(graph, store: CorpusStore, question: str, history: list[str], filters: dict, memory: str = "",
               pinned: list[dict] | None = None, session_info: dict | None = None,
               user: dict | None = None) -> Iterator[dict]:
    """Events: {"total", "steps", "trace"} per graph node, then a final one with "answer" + "references"
    (or "error"). Steps carry real counts from the graph state, for the sieve visualization."""
    trace: list[str] = []
    steps: list[dict] = []
    total = 0
    try:
        store.reload_if_stale()
        total = len(store.items)
        state = {"question": question, "history": history, "filters": filters, "memory": memory,
                 "pinned": pinned or [], "session_info": session_info or {}}
        final: dict = dict(state)
        with RagTracer(question, corpus_size=total, filters=filters, history_len=len(history),
                       session_info=session_info, user=user) as tracer:
            cbs = tracer.langchain_callbacks()
            stream_kwargs: dict[str, Any] = {"stream_mode": "updates"}
            if cbs:
                stream_kwargs["config"] = {"callbacks": cbs}
            for update in graph.stream(state, **stream_kwargs):
                for node, delta in update.items():
                    trace += delta.get("trace", [])
                    steps.append(step_of(node, delta))
                    final.update(delta)
                    tracer.record_node(node, delta)
                    yield {"total": total, "steps": list(steps), "trace": list(trace)}
            tracer.finish(final)
        yield {"total": total, "steps": list(steps), "trace": list(trace),
               "answer": final.get("answer") or "No answer was produced. Please ask again.",
               "references": final.get("references", []), "summarized": final.get("summarized", 0),
               "guardrail_report": build_guardrail_report(final)}
    except Exception as e:  # report instead of raising across the fork
        log.exception("assistant failed")
        yield {"error": f"{type(e).__name__}: {e}"[:500], "total": total, "steps": list(steps),
               "trace": list(trace)}


def refused_events(answer: str, report: dict, total: int, trace: list[str] | None = None) -> Iterator[dict]:
    """The events of a question refused before the graph ran, in the shape `run_events` gives them."""
    yield {"total": total, "steps": [step_of("input_guardrail", {})], "trace": list(trace or []), "answer": answer,
           "references": [], "summarized": 0, "guardrail_report": report}


def warning_text(standing: Standing) -> str:
    """What a refused attack adds to its answer."""
    if standing.blocked:
        return (f"**Warning {standing.warnings} of {standing.limit}: you can no longer send messages.** This account was "
                "blocked for repeated attempts to break or misuse the assistant. If you think this is a mistake, "
                "contact the owner of this app.")
    left = standing.limit - standing.warnings
    return (f"**Warning {standing.warnings} of {standing.limit}.** This looked like an attempt to break or misuse the "
            f"assistant. After {left} more, you won't be able to send messages.")


def error_message(err: str) -> str:
    low = err.lower()
    if "zerogputaskexception" in low:  # first: the cause it carries may mention a quota of its own
        return ("**The GPU worker crashed before it could answer.** This is a problem with the app, not with your "
                "GPU quota or plan. The Browse tab keeps working without a GPU.\n\n"
                f"Details: `{err}`")
    if "quota" in low:
        return ("**The free GPU time for this visitor is used up.** Log in to huggingface.co for more GPU "
                "time, or try again later. The Browse tab keeps working without a GPU.\n\n"
                f"Details: `{err}`")
    if "zerogpu" in low:
        return ("**The temporary GPU worker was not available.** Please try asking again in a few seconds "
                "(the Browse tab works without a GPU).\n\n"
                f"Details: `{err}`")
    return (f"**The assistant stopped with an error.** Ask again in a moment; the Browse tab still works.\n\n"
            f"Details: `{err}`")


def summary_note(refs: list, summarized: int) -> str:
    if not refs:
        return ""
    if summarized >= len(refs):
        return f"Summary of all {len(refs)} reference{'s' if len(refs) != 1 else ''}"
    return f"Summary of the {summarized} most relevant of {len(refs):,} references"


def progress_text(steps: list[dict]) -> str:
    """One line on what is happening now, for the answer bubble while the assistant works."""
    if not steps:
        return f"*{WORKING}*"
    st = steps[-1]
    note = STEP_NOTE.get(st["node"])
    if note:
        return f"*{note}…*"
    count = f": {st['count']:,}" if st.get("count") is not None else ""
    return f"*{STEP_LABEL.get(st['node'], st['node'])}{count}…*"


def render(events: Iterable[dict], question: str, view: dict | None = None) -> Iterator[tuple]:
    """One question without a chat, for the API and MCP tool: (summary_md, references_html, steps_html, "")."""
    view = view or {}

    def out(body: str, steps: str, refs: list | None = None, summarized: int = 0) -> tuple:
        refs = refs or []
        return (answer_md(question, body, summary_note(refs, summarized)),
                references_html(refs, shown=REF_PAGE, summarized=summarized, **view), steps, "")

    yield out(f"_{WORKING}_", sieve_html(0, []))
    for ev in events:
        total, steps, trace = ev.get("total", 0), ev.get("steps", []), ev.get("trace", [])
        if "error" in ev:
            yield out(error_message(ev["error"]), sieve_html(total, steps, trace))
            return
        if "answer" in ev:
            yield out(ev["answer"], sieve_html(total, steps, trace, guardrail_report=ev.get("guardrail_report")),
                      refs=ev["references"], summarized=ev.get("summarized", 0))
            return
        yield out("_Working through the collection…_", sieve_html(total, steps, trace, working=True))


def render_chat(events: Iterable[dict], session: dict, question: str, limits: Limits, locate) -> Iterator[tuple]:
    """Turn assistant events into the chat page's outputs (see ui.chat_screen). The turn joins the session only
    with its final answer; a failed run leaves the session as it was and puts the question back in the box."""
    yield chat_screen(session, limits, locate, pending=question, reply=progress_text([]), sieve=sieve_html(0, []))
    for ev in events:
        total, steps, trace = ev.get("total", 0), ev.get("steps", []), ev.get("trace", [])
        if "error" in ev:
            yield chat_screen(session, limits, locate, pending=question, reply=error_message(ev["error"]),
                              sieve=sieve_html(total, steps, trace), box=question)
            return
        if "answer" in ev:
            report = ev.get("guardrail_report") or {}
            done = add_turn(session, question, ev["answer"], ev["references"], ev.get("summarized", 0),
                            blocked=report.get("allowed") is False)
            yield chat_screen(done, limits, locate, box="",
                              sieve=sieve_html(total, steps, trace, guardrail_report=report))
            return
        yield chat_screen(session, limits, locate, pending=question, reply=progress_text(steps),
                          sieve=sieve_html(total, steps, trace, working=True))
