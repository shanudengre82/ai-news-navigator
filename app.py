"""AI News & Research Navigator — Hugging Face Space entry point (Gradio + ZeroGPU)."""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # tokenizers' thread pool is not fork-safe

if os.getenv("SPACE_ID"):  # on Spaces, keep caches and data in writable locations
    os.environ.setdefault("HF_HOME", "/tmp/hf-cache")
    os.environ.setdefault("DATA_DIR", "/tmp/ai-news-data")

import spaces  # noqa: E402  — must be imported before torch

import logging  # noqa: E402
from functools import partial  # noqa: E402

import gradio as gr  # noqa: E402

from ai_news.config import settings  # noqa: E402
from ai_news.fetchers import arxiv, load_sources  # noqa: E402
from ai_news.ingest import refresh, sync_from_hub  # noqa: E402
from ai_news.llm import (TwoStageReranker, keep_cuda_driver_asleep, load_chat_model,  # noqa: E402
                         load_embeddings)
from ai_news.rag.graph import build_graph  # noqa: E402
from ai_news.rag.nodes import RagNodes  # noqa: E402
from ai_news.store import CorpusStore  # noqa: E402
from ai_news import scheduler  # noqa: E402
from ai_news.assistant import (refused_events, render, render_chat, run_events,  # noqa: E402
                               warning_text)
from ai_news.atlas import locate_refs, research_map  # noqa: E402
from ai_news.cache import QueryCache  # noqa: E402
from ai_news.guardrails import (MAX_DRAFT_CHARS, check_input, check_output, check_result, redact_pii,  # noqa: E402
                                warning_rule)
from ai_news.observability import (build_guardrail_report, trace_cached_ask, trace_polish_run,  # noqa: E402
                                   trace_refusal)
from ai_news.post import keep_links  # noqa: E402
from ai_news.rag.prompts import POLISH  # noqa: E402
from ai_news.rag.nodes import to_candidate  # noqa: E402
from ai_news.session import (Limits, as_session, build_memory, est_tokens, pinned_refs, questions,  # noqa: E402
                             usage)
from ai_news.ui import (CITE_JS, CSS, FIT_JS, FONTS_HEAD, POP_JS, STEPS_EMPTY, THEME_JS, build_ui, chat_screen,  # noqa: E402
                        theme)
from ai_news.users import Accounts, HubFile, User, UserBook  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")


def _log_gpu_stack() -> None:
    """The versions that decide whether the ZeroGPU worker can start."""
    try:
        from importlib.metadata import version

        import torch
        log.info("GPU stack: torch %s (CUDA %s), spaces %s", torch.__version__, torch.version.cuda, version("spaces"))
    except Exception as e:  # diagnostics only: never stop the app over them
        log.warning("could not read the GPU stack versions: %s", e)


_log_gpu_stack()
keep_cuda_driver_asleep()  # before the first embedding, which runs on the CPU in this process

# ---- corpus (CPU) ----
store = CorpusStore(settings.data_dir, load_embeddings(settings.embed_model_id),
                    dataset_repo=settings.dataset_repo, hf_token=settings.hf_token,
                    retention_days=settings.retention_days)
store.pull()
store.load()

# ---- models: loaded once at import; ZeroGPU streams them to the GPU on the first @spaces.GPU call ----
llm = load_chat_model(settings.llm_backend, settings.llm_model_id, settings.llm_max_new_tokens, settings.hf_token)
reranker = TwoStageReranker(
    stage1_model_id=settings.rerank_model_id,
    stage2_model_id=settings.rerank_stage2_model_id,
    stage2_device=settings.rerank_stage2_device,
    stage1_top_k=settings.rerank_stage1_top_k,
    stage2_weight=settings.rerank_stage2_weight,
    mmr_lambda=settings.rerank_mmr_lambda,
)
nodes = RagNodes(
    llm, store, reranker, live_search=arxiv.search,
    guardrails_enabled=settings.guardrails_enabled,
    pii_mode=settings.guardrails_pii_mode,
    max_query_chars=settings.guardrails_max_query_chars,
    max_retrieved=settings.max_retrieved_posts,
    fast_analyze=settings.fast_analyze,
    grade_top=settings.grade_top,
    grade_skip_threshold=settings.grade_skip_threshold,
)
graph = build_graph(nodes)
query_cache = QueryCache(maxsize=settings.query_cache_size, ttl_seconds=settings.map_refresh_days * 86400.0)

LIMITS = Limits(settings.chat_max_turns, settings.chat_max_tokens, settings.chat_warn_at, settings.chat_memory_tokens)

# ---- users: warnings and blocks, kept in the main process ----
users = UserBook(settings.data_dir / "users.json", settings.max_warnings,
                 remote=HubFile(settings.users_repo, settings.hf_token) if settings.users_repo else None)
users.start()
accounts = Accounts(users, settings.login_required, settings.on_space, settings.admin_users)
if settings.on_space and not settings.users_repo:
    log.warning("USERS_REPO is not set: warnings and blocks are lost when the Space restarts")
if settings.on_space and not settings.admin_users:
    log.warning("no ADMIN_USERS: nobody can see the traces, unblock users or collect papers on demand")

SIGN_IN = "Sign in with Hugging Face first, with the button at the top of the page."
BLOCKED = ("**You can no longer send messages.** This account was blocked for repeated attempts to break or misuse the "
           "assistant. If you think this is a mistake, contact the owner of this app.")

sources_cfg = load_sources(settings.sources_file)
SOURCE_NAMES = (["arXiv"] if sources_cfg.get("arxiv", {}).get("enabled") else []) + \
               (["HF Daily Papers"] if sources_cfg.get("hf_daily_papers", {}).get("enabled") else []) + \
               [f["name"] for f in sources_cfg.get("rss", [])]


def run_refresh(collect: bool = False) -> str:
    """The scheduled refresh. `collect=True` is the admin's button: it fetches the sources even in pull mode, where
    the schedule only downloads what the GitHub Action collected."""
    pull_mode = settings.refresh_mode == "pull"
    can_push = settings.push_to_hub and bool(settings.hf_token)
    if pull_mode and not collect:
        msg = sync_from_hub(store)
    elif pull_mode and not (can_push and settings.dataset_repo):
        # Unsaved items would disappear at the next download, so do not spend minutes collecting them.
        return ("Nothing was collected, because this app cannot save new papers. Set DATASET_REPO and the secret "
                "HF_TOKEN (with write access to that dataset), and leave PUSH_TO_HUB on.")
    else:
        msg = refresh(store, settings.sources_file, settings.lookback_days, push=can_push, pull_first=pull_mode)
    query_cache.clear()
    research_map(store, max_age_days=settings.map_refresh_days, force=True)
    return msg


@spaces.GPU(duration=60)  # ZeroGPU reserves ~1.5x this from the visitor's daily quota
def _assistant_gpu(question: str, filters: dict, chat: dict):
    """Runs in the ZeroGPU worker: yields plain dicts (picklable) and reports errors as events."""
    yield from run_events(graph, store, question, chat.get("history", []), filters, memory=chat.get("memory", ""),
                          pinned=chat.get("pinned"), session_info=chat.get("info"), user=chat.get("user"))


def _error_text(e: Exception) -> str:
    """The error with its real cause. ZeroGPU's own message for a crashed worker is only the class name of the
    exception; the exception itself is in `.exception`."""
    cause = getattr(e, "exception", None)
    detail = f"{type(cause).__name__}: {cause}" if isinstance(cause, BaseException) else str(e)
    return f"{type(e).__name__}: {detail}"[:500]


def _guarded(events):
    """Turn ZeroGPU-level failures (quota, worker crash) into an error event instead of a bare toast."""
    try:
        yield from events
    except Exception as e:
        error = _error_text(e)
        log.exception("ZeroGPU call failed: %s", error)
        yield {"error": error}


def _trace_info(user: User) -> dict:
    """What a trace says about its user."""
    return {"id": user.id, "name": user.name, "kind": user.kind, "warnings": users.standing(user).warnings}


def _refuse_blocked(question: str, user: User, session_info: dict | None = None) -> None:
    check = check_result("user_standing", "blocked", "blocked after repeated warnings").to_dict()
    trace_refusal(question, {"allowed": False, "blocked_reason": "user blocked", "input_flags": ["user_blocked"],
                             "checks": [check]}, "user_blocked", session_info=session_info, user=_trace_info(user))


def _answer_events(question: str, user: User, filters: dict, chat: dict | None = None):
    """Screen the question here, before it can reach the cache or take a GPU slot; an attack earns a warning. The
    graph checks it again, as a second layer."""
    chat = chat or {}
    delta = nodes.input_guardrail({"question": question, "session_info": chat.get("info")})
    if not delta["guardrail_blocked"]:
        yield from _cached_or_gpu(question, filters, {**chat, "user": _trace_info(user)})
        return
    report, answer = build_guardrail_report(delta), delta["answer"]
    rule = warning_rule(report["checks"])
    if rule:
        standing = users.warn(user, rule, delta["question"])
        if standing.warnings:
            answer += "\n\n" + warning_text(standing)
    trace_refusal(question, report, "guardrail", session_info=chat.get("info"), user=_trace_info(user))
    yield from refused_events(answer, report, len(store.items), delta["trace"])


def _cached_or_gpu(question: str, filters: dict, chat: dict | None = None):
    """Serve repeat first questions from the LRU cache without acquiring a ZeroGPU slot. Follow-ups depend on
    their conversation, so they are never cached."""
    chat = chat or {}
    can_cache = not chat.get("memory") and not redact_pii(question).had_pii
    key = QueryCache.make_key(question, filters, corpus_tag=store.meta.get("last_refresh") or store.version)
    if can_cache:
        hit = query_cache.get(key)
        if hit is not None:
            trace_cached_ask(question, hit, filters=filters, user=chat.get("user"))
            rep = {**(hit.get("guardrail_report") or {}), "cached": True}
            yield {**hit, "guardrail_report": rep}
            return
    for ev in _guarded(_assistant_gpu(question, filters, chat)):
        if can_cache and "answer" in ev and ev.get("references"):
            query_cache.put(key, ev)
        yield ev


def _pinned(session: dict) -> list[dict]:
    """The last answer's main papers. A saved chat comes back from the browser, so its papers are read from the
    collection again by id instead of being trusted."""
    refs = pinned_refs(session)
    if not session.get("restored"):
        return refs
    with store._lock:
        return [to_candidate(store.items[c["id"]]) for c in refs if c.get("id") in store.items]


def _locate(refs: list[dict]) -> list[dict | None]:
    try:
        return locate_refs(store, refs)
    except Exception:  # the map is a companion to the answer: never lose the answer over it
        log.exception("could not place the references on the map")
        return [None] * len(refs)


def account_state(profile: gr.OAuthProfile | None = None, request: gr.Request | None = None) -> dict:
    """What the page needs to know about its visitor."""
    user = accounts.identify(profile, request)
    standing = users.standing(user) if user else None
    return {"signed_in": user is not None, "standing": standing, "admin": accounts.is_admin(profile)}


def chat_turn(message: str, session: dict, profile: gr.OAuthProfile | None = None,
              request: gr.Request | None = None):
    """One question in a chat. Gradio fills in `profile` and `request`; the page cannot. The sign-in, the block and
    the session limit are checked here, before any search or model runs."""
    session = as_session(session)
    question = (message or "").strip()
    if not question:
        yield chat_screen(session, LIMITS, _locate, box="")
        return
    user = accounts.identify(profile, request)
    if user is None:
        yield chat_screen(session, LIMITS, _locate, pending=question, reply=SIGN_IN, box=question)
        return
    use = usage(session, LIMITS)
    info = {"id": session["id"], "turn": use.turns + 1, "max_turns": use.max_turns, "tokens": use.tokens}
    if users.standing(user).blocked:
        _refuse_blocked(question, user, info)
        yield chat_screen(session, LIMITS, _locate, pending=question, reply=BLOCKED, box="")
        return
    if use.level == "full":
        check = check_result("session_budget", "blocked", f"{use.turns} questions, {use.tokens:,} tokens").to_dict()
        trace_refusal(question, {"allowed": False, "blocked_reason": "session full",
                                 "input_flags": ["session_full"], "checks": [check]}, "session_full",
                      session_info=info, user=_trace_info(user))
        yield chat_screen(session, LIMITS, _locate, box="")
        return
    memory = build_memory(session, LIMITS)
    chat = {"history": questions(session), "memory": memory, "pinned": _pinned(session),
            "info": {**info, "memory_tokens": est_tokens(memory)}}
    yield from render_chat(_answer_events(question, user, {}, chat), session, question, LIMITS, _locate)


def research_assistant(message: str, sources: list[str], source_type: str, window: str,
                       sort: str = "relevance", profile: gr.OAuthProfile | None = None,
                       request: gr.Request | None = None) -> tuple[str, str, str, str]:
    """Ask the AI research assistant. It searches the corpus (hybrid BM25 + vectors), keeps every item a
    cross-encoder finds relevant, has an LLM review and summarize the best ones, rewrites the query or searches
    arXiv live if needed, and returns a cited summary followed by every matching reference.

    Args:
        message: the research question
        sources: only list references from these sources (empty = all); does not narrow the search
        source_type: "any", "paper" or "blog"; only narrows the reference list
        window: only list references from this window, e.g. "Any time", "Last week", "Last month"
        sort: order of the reference list: "relevance", "date", "oldest" or "upvotes"
    """
    if not message or not message.strip():
        yield ("Type a question first, for example: *recent work on speculative decoding*.", "", STEPS_EMPTY,
               "")
        return
    user = accounts.identify(profile, request, api=True)
    if users.standing(user).blocked:
        _refuse_blocked(message, user)
        yield BLOCKED, "", STEPS_EMPTY, ""
        return
    # Filters narrow the list afterwards (see ui.refine), not the search: it finds everything that matches.
    view = {"sort": sort or "relevance", "source_type": source_type or "any", "window": window or "Any time",
            "sources": sources or None}
    yield from render(_answer_events(message, user, {}), message, view)


@spaces.GPU(duration=45)
def _polish_gpu(draft: str) -> str:
    """Runs in the ZeroGPU worker: one LLM call that rewrites the weekly post."""
    from langchain_core.messages import HumanMessage
    msg = [HumanMessage(content=POLISH.format(draft=draft))]
    if hasattr(llm, "bind"):
        try:
            return str(llm.bind(max_new_tokens=550).invoke(msg).content)
        except Exception:
            pass
    return str(llm.invoke(msg).content)


def polish_post(draft: str, profile: gr.OAuthProfile | None = None,
                request: gr.Request | None = None) -> tuple[str, str]:
    """Rewrite a draft post with the LLM; returns (text, note). Applies input/output guardrails and PII
    redaction, keeps the draft if the rewrite fails or drops a link, and traces the run. A refused draft earns no
    warning: it holds collected titles, and one that quotes an attack is not the visitor's doing."""
    if not draft or not draft.strip():
        return draft, "Build a draft first."
    user = accounts.identify(profile, request)
    if user is None:
        return draft, SIGN_IN
    who = _trace_info(user)
    if users.standing(user).blocked:
        note = "You can no longer use the AI rewrite: this account was blocked for repeated attempts to misuse the app."
        trace_polish_run(draft, draft, note, blocked=True, input_flags=["user_blocked"], user=who)
        return draft, note
    ig = check_input(
        draft,
        enabled=settings.guardrails_enabled,
        pii_mode=settings.guardrails_pii_mode,
        max_chars=MAX_DRAFT_CHARS,
        check_topic=False,
    )
    ig_pii = [f.to_dict() for f in ig.pii.findings]
    ig_checks = [c.to_dict() for c in ig.checks]
    if not ig.allowed:
        note = ig.blocked_reason or "The draft was blocked by safety/privacy guardrails."
        trace_polish_run(
            draft, draft, note, blocked=True, pii_detected=ig.pii.had_pii,
            input_flags=ig.flags, input_pii_findings=ig_pii, checks=ig_checks, user=who,
        )
        return draft, note
    try:
        raw = _polish_gpu(ig.sanitized_text)
        og = check_output(raw, enabled=settings.guardrails_enabled)
        out, note = keep_links(ig.sanitized_text, og.text)
        if ig.pii.had_pii and not note:
            note = f"Rewritten with AI (redacted PII: {', '.join(ig.pii.entity_types)}). Check it before posting."
        trace_polish_run(
            ig.sanitized_text, out, note, blocked=False,
            pii_detected=ig.pii.had_pii or og.pii.had_pii,
            input_flags=ig.flags, input_pii_findings=ig_pii,
            output_flags=og.flags, output_pii_findings=[f.to_dict() for f in og.pii.findings],
            checks=ig_checks + [c.to_dict() for c in og.checks], user=who,
        )
        return out, note
    except Exception as e:
        log.exception("ZeroGPU rewrite failed: %s", _error_text(e))
        note = f"The rewrite did not run ({type(e).__name__}). The draft is unchanged; try again later."
        trace_polish_run(
            ig.sanitized_text, draft, note, blocked=False, pii_detected=ig.pii.had_pii,
            input_flags=ig.flags, input_pii_findings=ig_pii, checks=ig_checks, user=who,
        )
        return draft, note


demo = build_ui(store, SOURCE_NAMES, research_assistant, partial(run_refresh, collect=True),
                pull_mode=settings.refresh_mode == "pull", polish_fn=polish_post, chat_fn=chat_turn, limits=LIMITS,
                locate=_locate, accounts=accounts, account_fn=account_state)

if settings.refresh_hours > 0:
    scheduler.start(run_refresh, settings.refresh_hours,
                    run_first_after=60 if settings.refresh_on_start or not store.items else None)
log.info("refresh mode: %s, every %s h", settings.refresh_mode, settings.refresh_hours)

if __name__ == "__main__":
    # THEME_JS first: applies the saved colour theme before the page paints. FIT_JS: lets the page scroll
    # inside the Spaces iframe.
    head = f"<script>{THEME_JS}</script>{FONTS_HEAD}<script>{FIT_JS}</script><script>{CITE_JS}{POP_JS}</script>"
    demo.queue(default_concurrency_limit=2).launch(theme=theme(), css=CSS, head=head, mcp_server=True,
                                                   show_error=True)
