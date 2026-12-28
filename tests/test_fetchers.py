import json

from ai_news.fetchers import arxiv, hf_papers, rss
from ai_news.fetchers.arxiv import search as live_search  # the real one: scripts/dev_app.py replaces arxiv.search
from ai_news.schema import canonical_url, make_id
from conftest import FIXTURES


def test_canonical_url_unifies_arxiv_variants():
    ids = {make_id(u) for u in ["http://arxiv.org/abs/2610.16201v1", "https://arxiv.org/pdf/2610.16201",
                                "https://huggingface.co/papers/2610.16201"]}
    assert len(ids) == 1
    assert canonical_url("https://x.com/a/?utm_source=rss") == "https://x.com/a"


def test_parse_arxiv_feed():
    items = arxiv.parse_feed((FIXTURES / "arxiv.xml").read_bytes())
    assert len(items) == 2
    it = items[0]
    assert it.source == "arXiv" and it.source_type == "paper"
    assert it.url.startswith("https://arxiv.org/abs/") and "v1" not in it.url
    assert it.pdf_url.startswith("https://arxiv.org/pdf/")
    assert it.authors and it.summary and "cs.CL" in it.categories
    assert it.published.startswith("20")


def test_parse_hf_daily_papers():
    items = hf_papers.parse(json.loads((FIXTURES / "daily_papers.json").read_text()))
    assert items and all(i.source == "HF Daily Papers" for i in items)
    assert items[0].url.startswith("https://arxiv.org/abs/")
    assert isinstance(items[0].upvotes, int)


def test_fetch_all_hf_papers_dedupes_and_filters_since_year(monkeypatch):
    from datetime import date

    from conftest import make_item

    p_2012 = make_item("Old 2012 paper", url="https://arxiv.org/abs/1201.0001", upvotes=5)
    p_2012.published = "2012-06-01T00:00:00+00:00"
    p_2008 = make_item("Too old 2008 paper", url="https://arxiv.org/abs/0801.0001", upvotes=9)
    p_2008.published = "2008-06-01T00:00:00+00:00"
    p_dup = make_item("Old 2012 paper", summary="Much longer summary", url="https://arxiv.org/abs/1201.0001", upvotes=42)
    p_dup.published = "2012-06-01T00:00:00+00:00"

    def fake_day(d):
        return [p_2012, p_2008] if d == date(2024, 1, 1) else [p_dup]

    monkeypatch.setattr(hf_papers, "_fetch_day", fake_day)
    got = hf_papers.fetch_all_hf_papers(since_year=2010, start_date=date(2024, 1, 1), end_date=date(2024, 1, 2), workers=2)
    assert len(got) == 1
    assert got[0].upvotes == 42 and got[0].summary == "Much longer summary"


def test_parse_rss_strips_html_and_skips_undated():
    items = rss.parse_feed((FIXTURES / "blog.xml").read_bytes(), "Example")
    assert len(items) == 1
    it = items[0]
    assert it.title == "Scaling test-time compute with verifiers"
    assert "<" not in it.summary and "reasoning" in it.summary
    assert it.source_type == "blog" and it.categories == ["reasoning"]


def test_parse_arxiv_rss_skips_replacements():
    items = arxiv.parse_rss((FIXTURES / "arxiv_rss.xml").read_bytes())
    assert [i.title for i in items] == ["Speculative Decoding at Scale"]
    it = items[0]
    assert it.summary == "We speed up LLM inference with draft models."
    assert it.authors == ["Ada Lovelace", "Alan Turing"]
    assert it.pdf_url == "https://arxiv.org/pdf/2610.11111"


def test_live_search_fails_fast_inside_the_gpu_window(monkeypatch):
    """It runs inside the 60 s GPU call: one attempt, short timeouts, and no sleeping on Retry-After."""
    import httpx
    import pytest

    from ai_news.fetchers import common
    calls, sleeps = [], []
    monkeypatch.setattr(common.time, "sleep", sleeps.append)

    def slow(url, **kw):
        calls.append(kw["timeout"])
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(common.httpx, "get", slow)
    with pytest.raises(httpx.ReadTimeout):
        live_search("mixture of experts")
    assert len(calls) == 1 and calls[0].connect + calls[0].read <= 15

    def throttled(url, **kw):
        calls.append(kw["timeout"])
        return httpx.Response(429, headers={"Retry-After": "60"}, request=httpx.Request("GET", url))

    monkeypatch.setattr(common.httpx, "get", throttled)
    with pytest.raises(httpx.HTTPStatusError):
        live_search("mixture of experts")
    assert len(calls) == 2 and sleeps == []
