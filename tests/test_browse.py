"""The Browse tab: the last days by date, or search results, in one list."""
import inspect
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from ai_news.schema import NewsItem
from ai_news.store import CorpusStore
from ai_news.ui import LATEST_DAYS, PER_DAY, build_ui

NOW = datetime.now(timezone.utc)
TODAY = NOW.date().isoformat()


def item(n, days_ago, title="Speculative decoding", source="arXiv", kind="paper", upvotes=0):
    at = datetime.combine(NOW.date() - timedelta(days=days_ago), datetime.min.time(), timezone.utc)
    return NewsItem(title=f"{title} no{n:03d}", summary="s", source=source, source_type=kind,
                    published=(at + timedelta(seconds=n)).isoformat(), url=f"https://x/{title[:4]}-{n}", upvotes=upvotes)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    store = CorpusStore(tmp_path_factory.mktemp("browse"), DeterministicFakeEmbedding(size=8))
    store.add([item(i, 0, upvotes=5 if i == 7 else 0) for i in range(60)]
              + [item(i, 1, title="Protein folding", source="Lab Blog", kind="blog") for i in range(3)]
              + [item(i, 40, title="Video diffusion") for i in range(2)])
    return build_ui(store, ["arXiv", "Lab Blog"], lambda *a: None, lambda: "")


def fn(demo, name):
    return next(f.fn for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name)


def browse(demo, query="", sources=None, kind="any", published="Any time", sort="relevance", name="browse", **kw):
    page, shown, more = fn(demo, name)(query, sources, kind, published, sort, **kw)
    return page, shown, more["visible"]


def titles(page):
    return re.findall(r"(\w+) (?:decoding|folding|diffusion)(?:</mark>)? no(\d+)", re.sub(r"</?mark>", "", page))


def test_an_empty_box_shows_the_last_days_by_date(demo):
    for query in ("", "   ", None):
        page, _, more = browse(demo, query)
        assert page.count('class="nv-day"') == 2 and f"last {LATEST_DAYS} days" in page and not more
        assert len(titles(page)) == PER_DAY + 3 and titles(page)[0] == ("Speculative", "007")
        assert "Pick this day under Published" in page and "Video" not in page
    page, _, _ = browse(demo, kind="blog")
    assert page.count('class="nv-day"') == 1 and len(titles(page)) == 3
    assert len(titles(browse(demo, sources=["Lab Blog"])[0])) == 3


def test_a_picked_day_shows_all_of_it(demo):
    page, shown, more = browse(demo, published=TODAY)
    assert len(titles(page)) == shown == 50 and more and titles(page)[0][1] == "007"  # most upvoted first
    page, shown, more = browse(demo, published=TODAY, name="browse_more", shown=shown)
    assert len(titles(page)) == 60 and shown == 100 and not more
    assert titles(browse(demo, published=TODAY, sort="date")[0])[0][1] == "059"


def test_a_window_or_sort_without_keywords_is_a_flat_list(demo):
    page, _, more = browse(demo, sort="date")
    assert "nv-day" not in page and "65 results, showing the first 50" in page and more
    assert "63 results" in browse(demo, published="Last week")[0]


def test_keywords_search_everything_within_the_chosen_dates(demo):
    page, _, more = browse(demo, "diffusion")
    assert "2 results" in page and "<mark>" in page and "nv-day" not in page and not more
    page, shown, more = browse(demo, "decoding")
    assert "60 results, showing the first 50" in page and more
    page, _, more = browse(demo, "decoding", name="browse_more", shown=shown)
    assert len(titles(page)) == 60 and not more
    assert "60 results" in browse(demo, "decoding", published=TODAY)[0]
    assert "Nothing matches" in browse(demo, "diffusion", published=TODAY)[0]


def test_clearing_the_box_brings_the_days_back(demo):
    cleared = fn(demo, "browse_cleared")
    typing = cleared("dif", None, "any", "Any time", "relevance")
    assert len(typing) == 3 and all(u == {"__type__": "update"} for u in typing)
    assert 'class="nv-day"' in cleared("", None, "any", "Any time", "relevance")[0]
    event = next(f for f in demo.fns.values() if f.fn is cleared)
    assert [e for _, e in event.targets] == ["change"]  # Gradio sends no "input" event for Backspace or Cut
    assert event.trigger_mode == "always_last"


def test_published_lists_the_windows_then_the_days(demo):
    update = fn(demo, "published_choices")()
    values = [v for _, v in update["choices"]]
    assert values[0] == update["value"] == "Any time" and values[6] == TODAY and len(values) == 8
    assert update["choices"][6][0].endswith("(60)")


def test_a_day_picked_in_the_chart_sets_the_published_filter(demo):
    pick = fn(demo, "pick_day")

    def click(day, current="Any time"):
        return pick(SimpleNamespace(_data={"day": day}), current)

    yesterday = (NOW.date() - timedelta(days=1)).isoformat()
    assert click(TODAY) == TODAY and click(yesterday, TODAY) == yesterday
    assert click(TODAY, TODAY) == "Any time"  # the same day again: every day is back
    for bad in ((NOW.date() - timedelta(days=5)).isoformat(), "not a day", None, ["x"]):  # not in the filter's choices
        assert click(bad) == {"__type__": "update"}
    assert pick(SimpleNamespace(_data=None), TODAY) == {"__type__": "update"}


def test_the_stats_sit_on_top_of_browse_and_every_bar_has_a_list(demo):
    tabs = next(b for b in demo.blocks.values() if type(b).__name__ == "Tabs")
    first = next(t for t in tabs.children if t.label == "Browse").children[0]
    event = next(f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "landing")
    assert event.outputs[0] is first
    page = fn(demo, "landing")()[0]
    assert len(re.findall(r'class="nv-bar[" ]', page)) == LATEST_DAYS
    choices = {v for _, v in fn(demo, "published_choices")()["choices"]}
    days = re.findall(r'data-nv-day="([^"]+)"', page)
    assert len(days) == 2 and set(days) <= choices


def test_the_api_keeps_its_arguments_and_survives_bad_ones(demo):
    search, latest = fn(demo, "search"), fn(demo, "latest")
    assert list(inspect.signature(search).parameters) == ["query", "sources", "source_type", "window", "sort"]
    assert list(inspect.signature(latest).parameters) == ["sources", "source_type", "day", "per_day"]
    assert "2 results" in search("diffusion") and search("diffusion", [], "any", "Any time", "relevance") == search("diffusion")
    assert latest([], "any", "all", 10) == latest()
    assert len(titles(latest(day=TODAY))) == 50
    assert "Nothing from this day" in latest(day="not a day")
    assert len(titles(latest(per_day=0))) == 5 + 3 and len(titles(latest(per_day=999))) == 50 + 3
