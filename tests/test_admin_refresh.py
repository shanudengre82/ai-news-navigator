"""Collecting new papers on demand: only an admin may, and only when the result can be kept."""
from dataclasses import replace

import gradio as gr
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from ai_news.auth import is_admin, parse_admins
from ai_news.config import Settings
from ai_news.store import CorpusStore
from ai_news.ui import build_ui

ADMINS = parse_admins("Owner", "helper, Second-Helper ,")


def profile(username):
    return gr.OAuthProfile({"name": "A Name", "preferred_username": username, "profile": "", "picture": ""})


def build(tmp_path, admins):
    """The UI, and the list that grows by one each time papers are collected."""
    calls = []
    store = CorpusStore(tmp_path, DeterministicFakeEmbedding(size=8))
    demo = build_ui(store, ["arXiv"], lambda *a: None, lambda: calls.append(1) or "Fetched <3> items", admins=admins)
    return demo, calls


def event(demo, name):
    return next(f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name)


def login_buttons(demo):
    return [b for b in demo.blocks.values() if isinstance(b, gr.LoginButton)]


def test_who_is_an_admin():
    assert ADMINS == {"owner", "helper", "second-helper"}
    assert is_admin("Owner", ADMINS) and is_admin("HELPER", ADMINS)
    assert not any(is_admin(name, ADMINS) for name in ("visitor", "own", "", None))
    assert not is_admin("owner", frozenset()) and not is_admin(None, frozenset())  # nobody configured: nobody may
    assert is_admin(None, None)  # no sign-in on your own machine


def test_the_space_owner_is_an_admin(monkeypatch):
    monkeypatch.setenv("SPACE_AUTHOR_NAME", "Owner")
    monkeypatch.setenv("ADMIN_USERS", "helper")
    assert Settings().admin_users == {"owner", "helper"}
    monkeypatch.delenv("SPACE_AUTHOR_NAME")
    monkeypatch.delenv("ADMIN_USERS")
    assert Settings().admin_users == frozenset()


@pytest.mark.parametrize("who", [None, "visitor"])
def test_visitors_cannot_collect(tmp_path, who):
    demo, calls = build(tmp_path, ADMINS)
    who = who and profile(who)
    with pytest.raises(gr.Error, match="Only an admin"):
        event(demo, "refresh_now").fn(who)
    assert not calls
    assert event(demo, "admin_controls").fn(who)["visible"] is False


def test_an_admin_collects(tmp_path):
    demo, calls = build(tmp_path, ADMINS)
    out, _, _ = event(demo, "refresh_now").fn(profile("owner"))
    assert len(calls) == 1 and "Fetched &lt;3&gt; items" in out
    assert event(demo, "admin_controls").fn(profile("owner"))["visible"] is True
    assert event(demo, "refresh_now").api_visibility == "private"


def test_the_button_starts_hidden_only_where_there_is_sign_in(tmp_path, monkeypatch):
    monkeypatch.setenv("OAUTH_CLIENT_ID", "id")
    # outside a Space, Gradio fakes the sign-in with this machine's own Hugging Face account
    monkeypatch.setattr("gradio.oauth._get_mocked_oauth_info", lambda: {"userinfo": {}})
    for admins, visible in ((ADMINS, False), (None, True)):
        demo, _ = build(tmp_path, admins)
        button = next(b for b in demo.blocks.values() if getattr(b, "value", "") == "Collect new papers now")
        assert button.parent.parent.visible is visible  # the column around the button's row
        assert len(login_buttons(demo)) == (admins is not None)
        public = {f.api_name for f in demo.fns.values() if f.api_visibility == "public"}
        assert public == {"research_assistant", "search", "weekly_post", "latest_feed", "status"}


def test_without_oauth_settings_there_is_no_login_button_to_crash_the_app(tmp_path, monkeypatch):
    monkeypatch.delenv("OAUTH_CLIENT_ID", raising=False)
    demo, _ = build(tmp_path, ADMINS)
    assert not login_buttons(demo)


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
