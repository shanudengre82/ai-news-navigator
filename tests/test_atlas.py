import re
from datetime import date, timedelta

import numpy as np
from langchain_core.embeddings import DeterministicFakeEmbedding

from ai_news.atlas import FIELDS, build_map, collection_stats, research_map, topic_of
from ai_news.store import CorpusStore
from ai_news.ui import papers_chart, stats_html
from conftest import make_item

TOPIC_WORDS = ["diffusion video editing", "reinforcement learning policy", "retrieval augmented generation",
               "robot manipulation grasping", "speech recognition audio"]


def _papers(n):
    return [make_item(f"{TOPIC_WORDS[i % 5]} study number {i}", age_days=i % 20, upvotes=i % 3,
                      url=f"https://arxiv.org/abs/2610.{10000 + i}") for i in range(n)]


def _clustered_vectors(n, d=32, seed=0):
    """Five well-separated groups, matching the topic of each title in _papers."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(5, d)) * 4
    return np.stack([centres[i % 5] + rng.normal(size=d) for i in range(n)])


def test_empty_map():
    assert build_map([], None) == {"topics": [], "papers": [], "links": []}


def test_map_structure_and_topics():
    items = _papers(60)
    m = build_map(items, _clustered_vectors(60))
    assert len(m["papers"]) == 60
    n_topics = len(m["topics"])
    assert 4 <= n_topics <= 36
    assert all(0 <= p["g"] < n_topics for p in m["papers"])
    assert sum(t["size"] for t in m["topics"]) == 60
    assert all(t["label"] for t in m["topics"])
    pairs = [(a, b) for a, b, _ in m["links"]]
    assert all(0 <= a < b < 60 for a, b in pairs), "links are between known papers, ordered, never to themselves"
    assert len(pairs) == len(set(pairs)), "no duplicate links"
    # papers from the same group should land in the same topic and be each other's neighbours
    same = sum(items[a].title.split()[0] == items[b].title.split()[0] for a, b in pairs)
    assert same / len(pairs) > 0.9
    labels = " ".join(t["label"] for t in m["topics"])
    assert any(w in labels for w in ("diffusion", "reinforcement", "retrieval", "robot", "speech"))


def test_topics_are_grouped_into_coloured_fields():
    items = _papers(400)
    m = build_map(items, _clustered_vectors(400))
    topics = m["topics"]
    slots = [t["slot"] for t in topics if t["size"]]
    assert None not in slots, "every topic with papers belongs to a field"
    assert sorted(set(slots)) == list(range(min(FIELDS, len(slots))))
    field_size = {f: sum(t["size"] for t in topics if t["slot"] == f) for f in set(slots)}
    assert [field_size[f] for f in sorted(field_size)] == sorted(field_size.values(), reverse=True)


def test_topic_of_maps_paper_urls(tmp_path):
    store = CorpusStore(tmp_path, DeterministicFakeEmbedding(size=16))
    papers = _papers(30)
    store.add(papers + [make_item("A lab blog post", source="Some Blog", source_type="blog",
                                  url="https://blog.example/post")])
    tags = topic_of(store)
    assert papers[0].url in tags and "https://blog.example/post" not in tags
    label, slot = tags[papers[0].url]
    assert label and 0 <= slot < FIELDS
    assert topic_of(store) is tags  # cached until the store changes


def test_research_map_papers_only_capped_and_cached(tmp_path):
    store = CorpusStore(tmp_path, DeterministicFakeEmbedding(size=16))
    store.add(_papers(30) + [make_item("A lab blog post", source="Some Blog", source_type="blog")])
    m = research_map(store, max_nodes=20)
    assert len(m["papers"]) == 20
    assert all(p["s"] == "arXiv" for p in m["papers"])
    assert (tmp_path / "atlas.json").exists()
    assert research_map(store, max_nodes=20) is m  # cached within 7-day weekly TTL
    store.add([make_item("A brand new paper on diffusion", url="https://arxiv.org/abs/2610.99999")])
    # Weekly TTL: minor additions do NOT rebuild the graph automatically
    assert research_map(store, max_nodes=20) is m
    # Explicit force=True or expired TTL rebuilds the graph
    m2 = research_map(store, max_nodes=20, force=True)
    assert m2 is not m
    assert research_map(store, max_nodes=20, max_age_days=0) is not m2


def test_research_map_empty_store(tmp_path):
    m = research_map(CorpusStore(tmp_path, DeterministicFakeEmbedding(size=8)))
    assert m["papers"] == [] and m["topics"] == []


def test_collection_stats(store):
    today = date.today()
    s = collection_stats(store, days=30, today=today)
    assert s["total"] == 5 and s["papers"] == 4 and s["posts"] == 1
    assert len(s["days"]) == 30 and s["days"][-1][0] == today
    # fixture ages: 1 (blog, not counted), 2 (paper) this week; 10 (paper) last week; 40 and 200 days are outside
    assert (s["week"], s["prev_week"]) == (1, 1)
    assert sum(p for _, p, _ in s["days"]) == 2 and sum(b for _, _, b in s["days"]) == 1


def test_stats_html(store, tmp_path):
    empty = collection_stats(CorpusStore(tmp_path / "e", DeterministicFakeEmbedding(size=8)))
    assert "being gathered" in stats_html(empty) and "nv-bar" not in stats_html(empty)
    stats = collection_stats(store)
    out = stats_html(stats)
    assert f"<dd>{stats['total']:,}</dd>" in out and "<dd>1</dd>" in out and "same as last week" in out
    assert "last 14 days" in out and "Busiest day:" in out and out.count("<table>") == 1
    # only the three days with something published can be picked: the list has nothing to show for the others
    assert len(re.findall(r'class="nv-bar[" ]', out)) == 14 and out.count("data-nv-day=") == 3
    assert "Pick a day to list it below" in out and "on the map<" not in out
    assert 'popovertarget="nv-days-pop"' in out and 'id="nv-days-pop" class="nv-pop nv-days" popover' in out


def test_stats_html_with_nothing_new(store):
    stats = collection_stats(store)
    stats["days"] = [(d, 0, b) for d, _, b in stats["days"]]
    stats["week"] = stats["prev_week"] = 0
    out = stats_html(stats)
    assert "No new papers in the last 14 days. The newest is from" in out and "nv-bar" not in out


def test_week_change():
    from ai_news.ui import _week_change
    assert _week_change(12, 10) == "up 20% on last week" and _week_change(5, 10) == "down 50% on last week"
    assert _week_change(3, 3) == "same as last week"
    assert _week_change(3, 0) == "the first week collected" and _week_change(0, 0) == ""


def test_papers_chart_bars():
    days = [(date(2026, 10, 1) + timedelta(days=i), i * 3, i % 2) for i in range(14)]
    out = papers_chart(days)
    assert len(re.findall(r'class="nv-bar[" ]', out)) == 14
    assert "so far today" in out  # the last day is today, still filling
    assert "--tone:0%" in out and "--tone:100%" in out
    assert 'data-nv-day="2026-10-01"' not in out and out.count('role="button"') == 13  # nothing came out on the first day
    assert 'aria-label="' in out and "Show this day" in out


def test_topic_colour_in_tags(monkeypatch):
    import ai_news.ui as ui
    monkeypatch.setattr(ui, "_topic_lookup", lambda url: ("agents", 2) if url == "https://on.map" else None)
    on = make_item("On the map", url="https://on.map")
    off = make_item("Not on the map", url="https://off.map")
    assert 'class="nv-topic" style="--c:var(--topic-3)"' in ui.row(on) and "nv-topic" not in ui.row(off)
    ref = {"title": "On the map", "url": "https://on.map", "source": "arXiv", "published": on.published}
    assert "nv-topic" in ui._ref_item(1, ref) and "nv-topic" in ui._ref_item(1, ref, compact=True)


def test_theme_menu_and_css(store):
    import ai_news.ui as ui
    head = ui.masthead_html(store)
    assert 'class="nv-theme-pick"' in head and all(f'value="{v}"' in head for v, _ in ui.THEMES)
    for name in ("mono", "sunset", "ocean"):
        assert f'html[data-nv-theme="{name}"], ' in ui.CSS and f'html[data-nv-theme="{name}"] .dark' in ui.CSS
    assert "--topic-1:#2a78d6" in ui.CSS and "%(" not in ui.CSS
    # Sources status dot must be scoped so it does not shrink the topic names on the map (.nv-dot)
    assert ".nv-sources .nv-dot {" in ui.CSS
    assert "\n.nv-dot {" not in ui.CSS
    # The map is never hidden by CSS any more: the chat only changes what it lights
    assert "nv-off" not in ui.CSS and "nv-asked" not in ui.CSS and ".nv-map-num" in ui.CSS


def test_map_payload_html_roundtrips_json():
    import html as _html
    import json
    from ai_news.ui import map_payload_html

    sample = {"topics": [{"label": "a & b", "size": 2}], "papers": [{"t": "X < Y"}], "links": [[0, 1, 0.9]]}
    out = map_payload_html(sample)
    assert 'class="nv-map-json"' in out and "hidden" in out
    inner = out.split(">", 1)[1].rsplit("<", 1)[0]
    assert json.loads(_html.unescape(inner)) == sample
