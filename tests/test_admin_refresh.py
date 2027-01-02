"""The Post and Sources tabs are the owner's. Collecting new papers also needs somewhere to keep them."""
from dataclasses import replace

import gradio as gr
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from ai_news.store import CorpusStore
from ai_news.ui import build_ui
from ai_news.users import Accounts, UserBook


def profile(username):
    return gr.OAuthProfile({"name": "A Name", "preferred_username": username, "profile": "", "picture": ""})


def build(tmp_path, on_space=True):
    """The UI, and the list that grows by one each time papers are collected."""
    calls = []
    accounts = Accounts(UserBook(tmp_path / "users.json"), login_required=False, on_space=on_space, admins=("Owner",))
    store = CorpusStore(tmp_path, DeterministicFakeEmbedding(size=8))
    demo = build_ui(store, ["arXiv"], lambda *a: None, lambda: calls.append(1) or "Fetched <3> items", accounts=accounts)
    return demo, calls


OWNER_HANDLERS = {"post_topic": ("Computer vision", ""), "post_rebuild": ("Computer vision", "", [], []),
                  "post_find": ("vision", [], []), "post_polish": ("a draft",)}


def event(demo, name):
    return next(f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name)


@pytest.mark.parametrize("who", [None, "visitor"])
def test_visitors_cannot_collect(tmp_path, who):
    demo, calls = build(tmp_path)
    who = who and profile(who)
    with pytest.raises(gr.Error, match="Only an admin"):
        event(demo, "refresh_now").fn(who)
    assert not calls


@pytest.mark.parametrize("who", [None, "visitor"])
def test_visitors_get_nothing_from_the_owner_tabs(tmp_path, monkeypatch, who):
    """Their handlers can be called without the page, so a hidden tab is not enough."""
    demo, _ = build(tmp_path)
    who = who and profile(who)
    monkeypatch.setattr("ai_news.ui.topic_matches", lambda *a, **k: pytest.fail("searched for a visitor"))
    monkeypatch.setattr("ai_news.ui.keyword_search", lambda *a, **k: pytest.fail("searched for a visitor"))
    assert [u["visible"] for u in event(demo, "show_owner_tabs").fn(who)] == [False, False]
    assert event(demo, "status").fn(who) == ""
    for name, args in OWNER_HANDLERS.items():
        ev = event(demo, name)
        assert ev.fn(*args, who) == [gr.skip()] * len(ev.outputs), name


def test_the_owner_gets_both_tabs(tmp_path):
    demo, _ = build(tmp_path)
    owner = profile("owner")
    assert [u["visible"] for u in event(demo, "show_owner_tabs").fn(owner)] == [True, True]
    assert "<table>" in event(demo, "status").fn(owner)
    for name, args in OWNER_HANDLERS.items():
        ev = event(demo, name)
        out = ev.fn(*args, owner)
        assert len(out) == len(ev.outputs) and gr.skip() not in out, name
        assert ev.api_visibility == "private"


def test_an_admin_collects(tmp_path):
    demo, calls = build(tmp_path)
    out, _, _ = event(demo, "refresh_now").fn(profile("owner"))
    assert len(calls) == 1 and "Fetched &lt;3&gt; items" in out
    assert event(demo, "refresh_now").api_visibility == "private"


def test_on_your_own_machine_anyone_may_collect(tmp_path):
    demo, calls = build(tmp_path, on_space=False)
    event(demo, "refresh_now").fn(None)
    assert len(calls) == 1
    assert [u["visible"] for u in event(demo, "show_owner_tabs").fn(None)] == [True, True]


def test_the_owner_tabs_start_hidden(tmp_path):
    demo, _ = build(tmp_path)
    button = next(b for b in demo.blocks.values() if getattr(b, "value", "") == "Collect new papers now")
    tabs = {b.label: b for b in demo.blocks.values() if isinstance(b, gr.Tab)}
    assert [name for name, tab in tabs.items() if tab.visible is False] == ["Post", "Sources"]
    box = button.parent.parent  # the column around the button's row
    assert box.parent is tabs["Sources"]
    assert box.parent.children[0] is box  # above the table of sources, which would push it off the screen


@pytest.fixture
def app(live):
    return live[0]


@pytest.fixture
def runs(app, monkeypatch):
    """Records which kind of refresh ran, and with what."""
    seen = []
    monkeypatch.setattr(app, "refresh", lambda *a, **kw: seen.append(("collect", kw)) or "collected")
    monkeypatch.setattr(app, "sync_from_hub", lambda *a: seen.append(("download", {})) or "downloaded")
    monkeypatch.setattr(app, "research_map", lambda *a, **kw: None)
    return seen


def configure(app, monkeypatch, **kw):
    base = dict(refresh_mode="pull", hf_token="t", dataset_repo="me/corpus", push_to_hub=True)
    monkeypatch.setattr(app, "settings", replace(app.settings, **{**base, **kw}))


def test_pull_mode_collects_only_on_demand(app, runs, monkeypatch):
    configure(app, monkeypatch)
    assert app.run_refresh() == "downloaded"  # the schedule
    assert app.run_refresh(collect=True) == "collected"
    assert runs == [("download", {}), ("collect", {"push": True, "pull_first": True})]


def test_fetch_mode_is_the_same_for_both(app, runs, monkeypatch):
    configure(app, monkeypatch, refresh_mode="fetch", hf_token=None)
    app.run_refresh()
    app.run_refresh(collect=True)
    assert runs == [("collect", {"push": False, "pull_first": False})] * 2


@pytest.mark.parametrize("missing", [{"hf_token": None}, {"dataset_repo": None}, {"push_to_hub": False}])
def test_pull_mode_does_not_collect_what_it_cannot_save(app, runs, monkeypatch, missing):
    configure(app, monkeypatch, **missing)
    assert app.run_refresh(collect=True).startswith("Nothing was collected")
    assert not runs


def test_the_app_wires_the_button_to_collecting(app, runs, monkeypatch):
    configure(app, monkeypatch)
    event(app.demo, "refresh_now").fn(None)  # load_app is a local run: no sign-in
    assert [kind for kind, _ in runs] == ["collect"]
