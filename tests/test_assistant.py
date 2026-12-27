import json
import os

from langchain_core.language_models import FakeListChatModel

from ai_news.assistant import message_text, render, run_events
from ai_news.rag.graph import build_graph
from ai_news.rag.nodes import RagNodes


def _graph(store, responses):
    return build_graph(RagNodes(FakeListChatModel(responses=responses), store))


def test_message_text_normalizes_gradio6_content():
    assert message_text("hi") == "hi"
    assert message_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "a b"
    assert message_text({"text": "x"}) == "x"
    assert message_text(None) == ""


def test_run_events_streams_trace_then_answer(store):
    analyze = json.dumps({"intent": "x", "search_queries": ["reasoning"], "date_window_days": None,
                          "source_type": "any"})
    grade = json.dumps([{"doc": i, "relevant": True, "digest": "d"} for i in range(1, 9)])
    events = list(run_events(_graph(store, [analyze, grade, "Answer [1]."]), store,
                             "test-time compute", ["an earlier question"], {}))
    assert all("trace" in e and "steps" in e for e in events)
    assert [st["node"] for st in events[-1]["steps"]] == [
        "input_guardrail", "analyze_query", "retrieve", "rerank",
        "grade_documents", "generate", "output_guardrail",
    ]
    assert events[-1]["total"] == len(store.items)
    assert events[-1]["answer"] == "Answer [1]." and events[-1]["references"]
    assert len(events) == 8  # seven nodes + final


def test_run_events_reports_errors_instead_of_raising(store):
    class Boom:
        def stream(self, *a, **k):
            raise ValueError("boom")

    events = list(run_events(Boom(), store, "q", [], {}))
    assert len(events) == 1 and events[0]["error"] == "ValueError: boom" and events[0]["steps"] == []


def test_render_shows_error_and_references():
    outs = list(render([{"error": "RuntimeError: cuda", "total": 10, "steps": []}], "new q"))
    assert all(len(o) == 4 for o in outs)  # the public API's four outputs
    answer, refs, sieve, last = outs[-1]
    assert "RuntimeError: cuda" in answer and "new q" in answer and refs == "" and last == ""

    ref = {"title": "T", "url": "https://arxiv.org/abs/1", "source": "arXiv", "source_type": "paper",
           "published": "2026-10-01T00:00:00+00:00", "digest": "because", "summary": "abstract"}
    other = {**ref, "title": "U", "url": "https://arxiv.org/abs/2", "digest": "", "summary": "the abstract of U"}
    steps = [{"node": "analyze_query", "count": None}, {"node": "retrieve", "count": 30}]
    events = [{"total": 2000, "steps": steps[:1], "trace": ["**Analyze** → x"]},
              {"total": 2000, "steps": steps, "trace": ["**Analyze** → x", "**Retrieve** → 30"]},
              {"total": 2000, "steps": steps, "trace": [], "answer": "A [1]", "references": [ref, other],
               "summarized": 1}]
    outs = list(render(events, "q"))
    assert "Reading your question" in outs[1][2]                 # steps panel shows the current step
    answer, refs, sieve, _ = outs[-1]
    assert "A [1]" in answer and "Summary of the 1 most relevant of 2 references" in answer
    assert "https://arxiv.org/abs/1" in refs and "because" in refs and "Model summary" in refs
    assert "the abstract of U" in refs and "From the abstract" in refs     # unreviewed: abstract instead
    assert "2,000" in sieve and ">30<" in sieve


def test_references_sort_filter_and_page_keep_numbers():
    from ai_news.ui import has_more, references_html, view_refs
    refs = [{"title": f"T{i}", "url": f"https://x/{i}", "source": "arXiv" if i % 2 else "OpenAI Blog",
             "source_type": "paper" if i % 2 else "blog", "published": f"2026-10-{10 + i:02d}T00:00:00+00:00",
             "upvotes": i, "summary": "s"} for i in range(1, 7)]
    assert [n for n, _ in view_refs(refs)] == [1, 2, 3, 4, 5, 6]
    assert [n for n, _ in view_refs(refs, sort="date")] == [6, 5, 4, 3, 2, 1]
    assert [n for n, _ in view_refs(refs, sort="oldest")] == [1, 2, 3, 4, 5, 6]
    assert [n for n, _ in view_refs(refs, sort="upvotes", source_type="blog")] == [6, 4, 2]
    assert [n for n, _ in view_refs(refs, sources=["arXiv"])] == [1, 3, 5]
    page = references_html(refs, shown=2, source_type="blog", summarized=2)
    assert page.count("<li") == 2 and "[2]" in page and "[4]" in page and "showing 2" in page
    assert "(1 cited in the summary is hidden)" in page               # [1] is a paper, filtered out
    assert has_more(refs, 2, source_type="blog") and not has_more(refs, 3, source_type="blog")


def test_sieve_bars_shrink_with_counts():
    import re

    from ai_news.ui import STEPS_EMPTY, sieve_html
    html = sieve_html(3000, [{"node": "retrieve", "count": 300}, {"node": "rerank", "count": 40},
                             {"node": "grade_documents", "count": 8}])
    kept = [float(w) for w in re.findall(r'class="kept" style="width:([\d.]+)%', html)]
    assert kept == sorted(kept, reverse=True) and kept[0] == 100.0
    assert html.count('class="was"') == 2                       # retrieve and rerank filter; grading reviews
    assert sieve_html(10, []) == STEPS_EMPTY


def test_store_lock_is_usable_in_forked_child(store):
    with store._lock:  # parent holds the lock while forking, like a running background refresh
        pid = os.fork()
        if pid == 0:
            ok = store._lock.acquire(timeout=2)
            os._exit(0 if ok else 1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


def test_quota_errors_get_a_friendly_hint():
    from ai_news.assistant import error_message
    msg = error_message("Error: 'You have exceeded your ZeroGPU quota (180s requested vs. 179s left).'")
    assert "Log in" in msg and "quota" in msg


def test_a_crashed_gpu_worker_is_not_blamed_on_the_quota():
    from ai_news.assistant import error_message
    msg = error_message("ZeroGPUTaskException: RuntimeError: disk quota exceeded")
    assert "GPU worker crashed" in msg and "disk quota exceeded" in msg
    assert "Log in" not in msg and "few seconds" not in msg
    assert "try asking again" in error_message("ZeroGPUTaskAborted: GPU task aborted")


def test_references_show_match_scores_and_warn_on_low_matches():
    from ai_news.ui import references_html
    base = {"url": "https://x/1", "source": "arXiv", "source_type": "paper",
            "published": "2026-10-01T00:00:00+00:00", "summary": "s"}
    refs = [{**base, "title": "Good", "relevance": 0.87},
            {**base, "title": "Close", "relevance": 0.012, "weak": True},
            {**base, "title": "Off", "relevance": 0.001, "weak": True, "rejected": True}]
    html = references_html(refs)
    assert "Match 87%" in html and "Low match 1%" in html and "Low match &lt;1%" not in html
    assert "Low match <1% · the model judged it off-topic" in html
    assert "Only 1 reference matched your question well. 2 more with low match scores are shown" in html
    assert "nv-warn" not in references_html(refs[:1])
    assert "No reference matched your question well" in references_html(refs[1:])


def test_compact_references_say_the_same_in_less_room():
    from ai_news.ui import references_html
    base = {"source": "arXiv", "source_type": "paper", "published": "2026-10-01T00:00:00+00:00"}
    refs = [{**base, "url": "https://x/1", "title": "A <b>", "summary": "abstract one", "digest": "the summary", "relevance": 0.87},
            {**base, "url": "https://x/2", "title": "B", "summary": "word " * 300, "relevance": 0.01, "weak": True},
            {**base, "url": "https://x/3", "title": "C", "summary": ""}]
    full, small = references_html(refs), references_html(refs, compact=True)
    for page in (full, small):
        assert all(f'id="nv-ref-{n}"' in page and f'href="https://x/{n}"' in page for n in (1, 2, 3))
        assert "Match 87%" in page and "Low match 1%" in page and "nv-warn" in page and "A &lt;b&gt;" in page
    assert "<h2>References</h2>" in full and "<details" not in full  # the API's page is as it was
    assert "<h2>" not in small and small.count("<details") == 2      # nothing to open without a summary
    assert "<summary>Summary</summary>" in small and "<summary>Abstract</summary>" in small and "abstract one" not in small


def test_latest_groups_the_last_10_days_by_date():
    from datetime import date

    from ai_news.schema import NewsItem
    from ai_news.ui import day_groups, latest_day_html, latest_html

    def item(n, day, upvotes=0, kind="paper"):
        return NewsItem(title=f"Item {n}", summary="s", source="arXiv", source_type=kind,
                        published=f"2026-10-{day:02d}T0{n % 10}:00:00+00:00", url=f"https://x/{n}", upvotes=upvotes)

    items = [item(1, 26), item(2, 25, upvotes=3), item(3, 25, kind="blog"), item(4, 25), item(5, 17), item(6, 16)]
    groups = day_groups(items, today=date(2026, 10, 26))
    assert [d.day for d, _ in groups] == [26, 25, 17]  # newest first, 16 Oct is 11 days back, empty days skipped
    assert [it.title for it in groups[1][1]] == ["Item 2", "Item 4", "Item 3"]  # most upvoted, then newest

    page = latest_html(groups, per_day=2)
    assert "Monday 26 Oct 2026" in page and "Sunday 25 Oct 2026" in page
    assert "2 papers, 1 blog post" in page and "Showing the top 2 of 3" in page
    assert page.count('class="nv-item"') == 4
    assert "Nothing new in the last 10 days" in latest_html([], 10)

    one = latest_day_html(*groups[1], shown=2)
    assert one.count('class="nv-item"') == 2 and "Showing 2 of 3" in one
