"""Gradio Blocks UI: a reading desk for AI research.

Design: serif (Newsreader) for what you read, sans (Hanken Grotesk) for what you operate. The one
expressive element is the sieve, which shows how the collection narrows to the few items worth reading.
Teal means "kept", ochre means "filtered out"; no other accent colors.
"""

from __future__ import annotations

import html
import json
import math
import os
import random
import re
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Callable

import gradio as gr

from ai_news.atlas import collection_stats, research_map, topic_of
from ai_news.chat_view import (can_continue, focus_html, focus_payload, full_html, gate_html, last_answered,
                               messages, meter_html, results_of, turn_of_message)
from ai_news.config import settings as app_settings
from ai_news.fetchers.common import parse_iso
from ai_news.guardrails import get_guardrail_catalog
from ai_news.history import add_entry, find, history_html, make_entry, restore
from ai_news.observability import read_recent_traces, trace_user
from ai_news.post import (DEFAULT_PICKS, LINKEDIN_LIMIT, OTHER, TOPICS, URL_RE, WEEK_DAYS, category_count, draft_post,
                          fold_preview, topic_matches, topic_spec)
from ai_news.rag.state import Candidate
from ai_news.schema import NewsItem
from ai_news.search import DATE_WINDOWS, highlight, keyword_search
from ai_news.session import Limits, as_session, carry_over, new_session, usage
from ai_news.store import CorpusStore
from ai_news.users import Accounts

TYPE_CHOICES = [("All", "any"), ("Papers", "paper"), ("Blog posts", "blog")]
EXAMPLES = [
    "What are the latest approaches to scaling test-time compute for reasoning models?",
    "Which new open-weight multimodal models were released this month?",
    "Recent papers on making RAG more faithful with citations",
    "Efficient fine-tuning of LLMs: LoRA and its newer variants",
    "What's new in AI agents that use tools and browse the web?",
]


def pick_example(previous: int | None = None) -> int:
    """The index of the one example the empty chat offers: random, but not the one offered last time."""
    return random.choice([i for i in range(len(EXAMPLES)) if i != previous])


def example_at(index) -> str:
    """The example behind a click in the pop-up. The page sends only its number; anything else asks nothing."""
    return EXAMPLES[index] if type(index) is int and 0 <= index < len(EXAMPLES) else ""


def examples_html() -> str:
    """The "Examples" button and its pop-up. The browser's own popover: Esc or a click outside closes it."""
    items = "".join(f'<li><button type="button" data-nv-example="{i}">{html.escape(q)}</button></li>'
                    for i, q in enumerate(EXAMPLES))
    return ('<div class="nv-ex"><button type="button" class="nv-ex-open nv-pop-open" popovertarget="nv-ex-pop" aria-haspopup="dialog" '
            'aria-expanded="false">Examples</button><div id="nv-ex-pop" class="nv-ex-pop nv-pop" popover role="dialog" '
            f'aria-label="Example questions"><p>Pick a question to ask it</p><ul>{items}</ul></div></div>')


ABOUT_MD = Path(__file__).with_name("about.md").read_text(encoding="utf-8")
ASK_PLACEHOLDER = "Ask about AI research, then follow up"
ASK_EMPTY = ("### What do you want to read about?\n\nAsk in your own words. Every answer cites papers and posts from the "
             "collection, and the map lights up where they are.")

FONTS_HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
              '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
              '<link href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;'
              '0,6..72,500;0,6..72,600;1,6..72,400&display=swap" rel="stylesheet">')

# Gradio 6.30 sizes the Spaces iframe itself but stops growing it after a few quick grows (streaming,
# font loads), so the page could not scroll. This reports the real content height to the parent instead.
# It measures content-sized elements: main, .wrap and the columns stretch to the iframe and would feed back.
# In that iframe 100vh is the whole page, not the window, so --nv-win holds a height to lay the Ask page out in.
FIT_JS = """
(() => {
  if (window.__nvFit) return; window.__nvFit = true;
  if (window.parent !== window) document.documentElement.style.setProperty('--nv-win', Math.max(600, screen.availHeight - 200) + 'px');
  const measure = () => {
    const root = document.querySelector('.gradio-container');
    if (!root) return 0;
    let bottom = 0;
    for (const el of root.querySelectorAll('main .block, main button, main [role=tablist]')) {
      if (!el.offsetParent) continue;  // a hidden tab
      const inner = el.parentElement.closest('.nv-log, .nv-side');  // scrolls inside: what overflows takes no room
      bottom = Math.max(bottom, (inner || el).getBoundingClientRect().bottom);
    }
    const foot = root.querySelector('footer');
    return Math.ceil(bottom - root.getBoundingClientRect().top + (foot ? foot.offsetHeight : 0) + 48);
  };
  let raf = 0;
  const report = () => {
    raf = 0;
    const h = measure();
    if (h && window.parentIFrame && Math.abs(h - window.innerHeight) > 2) window.parentIFrame.size(h);
  };
  const schedule = () => { if (!raf) raf = requestAnimationFrame(report); };
  const start = () => {
    const main = document.querySelector('.gradio-container main');
    if (!main) return setTimeout(start, 300);
    new ResizeObserver(schedule).observe(main);
    new MutationObserver(schedule).observe(main, {childList: true, subtree: true, attributes: true});
    window.addEventListener('message', schedule);  // the parent's iframe-resizer handshake
    schedule();
  };
  start();
})();
"""

# The research map: 3d-force-graph (three.js inside) from a CDN, pinned. The page asks the server for the map
# with server.map_data() once it has mounted, so the ~0.5 MB of nodes stays out of the page config and the API.
MAP_HEAD = '<script src="https://cdn.jsdelivr.net/npm/3d-force-graph@1.80.1/dist/3d-force-graph.min.js"></script>'
MAP_HTML = """
<section class="nv-map" aria-label="3D map of the papers in the collection">
  <div class="nv-map-canvas"></div>
  <div class="nv-map-labels" aria-hidden="true"></div>
  <div class="nv-map-bar">
    <button type="button" class="nv-map-reset">Reset view</button>
    <button type="button" class="nv-map-size" aria-expanded="false">Expand</button>
  </div>
  <p class="nv-map-hint">Drag to turn, scroll to zoom, right-drag to pan. Click a paper or a topic. Newer papers have a stronger colour.</p>
  <aside class="nv-map-card" hidden aria-live="polite"></aside>
  <p class="nv-map-msg">Loading the map…</p>
</section>
"""
# the bars on the Browse tab: a day picked by mouse or keyboard goes to the server, which sets the Published filter
STATS_JS = """
const pick = e => {
  const b = e.target.closest('[data-nv-day]');
  if (!b) return;
  e.preventDefault();
  trigger('click', {day: b.dataset.nvDay});
};
element.addEventListener('click', pick);
element.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') pick(e); });
"""
# marks the bar of the day the Published filter holds, however it was picked
MARK_DAY_JS = """(day) => document.querySelectorAll('.nv-bar[data-nv-day]').forEach(b => {
  const on = b.dataset.nvDay === day;
  b.classList.toggle('on', on); b.setAttribute('aria-pressed', on);
})"""
# the history panel: a click on a saved question sends its id; expanding a group stays in the browser
HIST_JS = """
element.addEventListener('click', e => {
  const b = e.target.closest('[data-nv-entry]');
  if (b) trigger('click', {entry: b.dataset.nvEntry});
});
"""
# the examples pop-up (POP_JS places it): closed for business while an answer runs
EXAMPLES_JS = """
const pop = element.querySelector('.nv-ex-pop');
let hold = 0;  // after a pick, until the server's first update locks the input: one click, one question
const busy = () => Date.now() < hold || !!document.querySelector('.nv-composer textarea:disabled');
pop.addEventListener('beforetoggle', e => { if (e.newState === 'open' && busy()) e.preventDefault(); });
pop.addEventListener('click', e => {
  const b = e.target.closest('[data-nv-example]');
  if (!b) return;
  pop.hidePopover();
  if (busy()) return;
  hold = Date.now() + 4000;
  trigger('click', {example: +b.dataset.nvExample});
});
"""
HIST_CLEAR_JS = "(h) => (h && h.length && confirm('Clear all saved questions in this browser?')) ? [] : h"
HISTORY_SECRET = os.getenv("HISTORY_SECRET", "ai-research-navigator-history")
SAVED_STEPS = ("<div class='nv-steps-empty'>This chat was saved, so the steps behind its answers are not kept. "
               "Ask a new question to see them here.</div>")
# Pop-ups (.nv-pop) open under their button, inside the window. On the page, not on each part: the server may redraw them.
POP_JS = """
(() => {
  if (window.__nvPop) return; window.__nvPop = true;
  document.addEventListener('toggle', e => {
    const pop = e.target;
    if (!pop.classList || !pop.classList.contains('nv-pop')) return;
    const open = document.querySelector(`[popovertarget="${pop.id}"]`), on = e.newState === 'open';
    if (!open) return;
    open.setAttribute('aria-expanded', on);
    if (!on) return;
    const b = open.getBoundingClientRect(), wide = document.documentElement.clientWidth;
    pop.style.left = Math.max(12, Math.min(b.right - pop.offsetWidth, wide - pop.offsetWidth - 12)) + window.scrollX + 'px';
    pop.style.top = b.bottom + 6 + window.scrollY + 'px';
  }, true);  // toggle does not bubble
})();
"""
# A [n] in an answer is a link to #nv-cite-<turn>-<n>: open it on the map (which listens for nv-cite) and find it in the
# list beside the chat, instead of following it. Runs from the page head, so it works even when the map could not load.
# The list may still show another answer: the same click asks the server for this one, so it waits for that.
CITE_JS = """
(() => {
  if (window.__nvCite) return; window.__nvCite = true;
  let wait = null;
  const reveal = (turn, n) => {
    const li = document.querySelector(`.nv-refs-list[data-nv-turn="${turn}"] #nv-ref-${n}`);
    if (!li) return false;
    document.querySelectorAll('.nv-refs-list li.on').forEach(x => x.classList.remove('on'));
    li.classList.add('on');
    li.scrollIntoView({block: 'nearest', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
    return true;
  };
  document.addEventListener('click', e => {
    const a = e.target.closest && e.target.closest('a[href*="#nv-cite-"]');
    if (!a) return;
    e.preventDefault();
    const m = a.getAttribute('href').match(/#nv-cite-(\\d+)-(\\d+)/);
    if (!m) return;
    const turn = +m[1], n = +m[2], side = document.querySelector('.nv-side');
    document.dispatchEvent(new CustomEvent('nv-cite', {detail: {turn, n}}));
    if (wait) wait();
    if (!side) return;
    const tab = side.querySelector('[role=tab]');  // References is the first
    if (tab && tab.getAttribute('aria-selected') !== 'true') tab.click();
    const obs = new MutationObserver(() => look()), timer = setTimeout(() => wait && wait(), 8000);
    wait = () => { obs.disconnect(); clearTimeout(timer); wait = null; };
    const look = () => { if (reveal(turn, n)) wait && wait(); };
    obs.observe(side, {childList: true, subtree: true, attributes: true, attributeFilter: ['data-nv-turn']});
    requestAnimationFrame(look);
  }, true);
})();
"""
# wide screens only: on a phone it would open the keyboard
# LinkedIn takes plain text only, so the post's text is copied, not the preview's links and bold
COPY_POST_JS = """async (text) => {
  try { await navigator.clipboard.writeText(text || ''); return 'Copied'; }
  catch (e) { return 'Could not copy: use the Edit tab'; }
}"""
COPY_RESET_JS = "() => new Promise(done => setTimeout(() => done('Copy post'), 1800))"
FOCUS_BOX_JS = ("() => { if (matchMedia('(min-width: 821px)').matches) setTimeout(() => document.querySelector("
                "'.nv-composer textarea:not([disabled])')?.focus({preventScroll: true}), 60); }")
MAP_JS = r"""
(async () => {
  const root = element.querySelector('.nv-map');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = '1';
  const box = root.querySelector('.nv-map-canvas'), labelsEl = root.querySelector('.nv-map-labels');
  const card = root.querySelector('.nv-map-card'), msg = root.querySelector('.nv-map-msg');
  const say = t => { msg.textContent = t; msg.hidden = !t; };
  const meta = p => [p.s, p.d].concat(p.v ? [p.v + (p.v === 1 ? ' upvote' : ' upvotes')] : []).map(esc).join(', ');
  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  for (let i = 0; i < 40 && typeof ForceGraph3D === 'undefined'; i++) await new Promise(r => setTimeout(r, 150));
  if (typeof ForceGraph3D === 'undefined') return say('The map library could not be loaded. Check your connection and reload.');
  const probe = document.createElement('canvas');
  if (!(probe.getContext('webgl2') || probe.getContext('webgl'))) return say('This browser has WebGL turned off, so the 3D map cannot be shown.');
  const readDomData = () => {
    const el = document.querySelector('.nv-map-json');
    if (!el || !el.value) return null;
    try { return JSON.parse(el.value); } catch (e) { console.error(e); return null; }
  };
  let data = readDomData();
  if (!data) {
    data = await new Promise(resolve => {
      const done = v => { obs.disconnect(); clearTimeout(timer); resolve(v); };
      const obs = new MutationObserver(() => { const d = readDomData(); if (d) done(d); });
      obs.observe(document.querySelector('.nv-band') || document.body, {childList: true, subtree: true});
      const timer = setTimeout(() => done(readDomData()), 12000);
    });
  }
  if (!data && typeof server !== 'undefined' && server.map_data) {
    try { data = await server.map_data(); } catch (e) { console.error(e); }
  }
  if (!data) return say('The map could not be loaded. Reload the page to try again.');
  const T = data.topics || [], P = data.papers || [];
  if (!P.length) return say('The map appears once the collection has papers.');
  say('');

  // nodes: topic hubs first (ids "t0".."tN"), then papers (ids 0..n-1); every paper links to its hub
  const hubs = T.map((t, g) => ({id: 't' + g, hub: true, g, label: t.label, size: t.size, x: t.pos[0], y: t.pos[1], z: t.pos[2]}));
  const papers = P.map((p, i) => ({id: i, i, ...p, x: p.pos[0], y: p.pos[1], z: p.pos[2]}));
  const links = papers.map(p => ({source: p.i, target: 't' + p.g, hub: true}))
    .concat((data.links || []).map(([a, b, w]) => ({source: a, target: b, w})));
  const near = P.map(() => []);
  for (const [a, b, w] of data.links || []) { near[a].push([b, w]); near[b].push([a, w]); }
  near.forEach(l => l.sort((x, y) => y[1] - x[1]));
  const members = T.map(() => []);
  papers.forEach(p => members[p.g] && members[p.g].push(p.i));
  members.forEach(m => m.sort((a, b) => (P[b].v - P[a].v) || P[b].d.localeCompare(P[a].d)));

  // colour: papers on a teal ramp by recency (newest strongest), hubs in ink; a selection dims the rest
  const days = P.map(p => Date.parse(p.d) || 0).filter(Boolean);
  // over the last 14 days, ending today (UTC): older papers stay pale
  const DAY = 864e5, now = new Date(), d1 = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
  const d0 = d1 - 13 * DAY;
  let pal = {};
  const mix = (a, b, t) => {
    const h = s => [1, 3, 5].map(k => parseInt(s.slice(k, k + 2), 16));
    const [x, y] = [h(a), h(b)];
    return '#' + x.map((v, k) => Math.round(v + (y[k] - v) * t).toString(16).padStart(2, '0')).join('');
  };
  const readPalette = () => {
    const css = n => getComputedStyle(root).getPropertyValue(n).trim();
    pal = {bg: css('--paper') || '#F5F7F9', ink: css('--ink') || '#1B2440', old: css('--map-old') || '#A9C9C3',
           fresh: css('--kept') || '#0F7B6C', link: css('--map-link') || '#C9D4DD', dim: css('--map-dim') || '#DDE3EA',
           topics: [1, 2, 3, 4, 5, 6, 7, 8].map(k => css('--topic-' + k) || '#2a78d6'),
           other: css('--topic-other') || '#9AA3B2'};
  };
  readPalette();
  const age = p => Math.min(1, Math.max(0, ((Date.parse(p.d) || d0) - d0) / (d1 - d0)));
  let sel = null, lit = null;  // the selected node and the set of highlighted node ids
  // colour is the field (related topics grouped, one hue each); recency is paleness
  const topicColor = g => { const s = T[g] ? T[g].slot : null; return s == null ? pal.other : pal.topics[s]; };
  const topicVar = g => { const s = T[g] ? T[g].slot : null; return s == null ? 'var(--topic-other)' : `var(--topic-${s + 1})`; };
  // the chat's papers: `cur` maps a node id to its [n] in the active answer, `trail` holds earlier answers' papers.
  // A paper or topic picked by hand (`lit`) wins until it is closed.
  let cur = new Map(), trail = new Set(), curHubs = new Set();
  const chatting = () => cur.size > 0 || trail.size > 0;
  const nodeColor = n => {
    if (!lit && chatting() && sel !== n) {
      if (cur.has(n.id) || curHubs.has(n.id)) return topicColor(n.g);
      return trail.has(n.id) ? mix(pal.bg, topicColor(n.g), 0.5) : pal.dim;
    }
    if (lit && !lit.has(n.id)) return pal.dim;
    if (n.hub) return topicColor(n.g);
    if (sel === n) return pal.ink;
    return mix(pal.bg, topicColor(n.g), 0.55 + 0.45 * Math.pow(age(n), 1.2));
  };
  const nodeVal = n => (!lit && chatting()) ? (cur.has(n.id) ? 11 : trail.has(n.id) ? 5 : n.hub ? 6 : 0.4) : (lit && !lit.has(n.id) ? 0.35 : 1) *
    (n.hub ? 10 + Math.sqrt(n.size) * 2 : 1 + Math.log1p(n.v || 0) * 1.6);
  const linkTouches = l => sel ? (l.source === sel || l.target === sel)
                               : (!lit && cur.has(l.source.id) && (cur.has(l.target.id) || curHubs.has(l.target.id)));

  const Graph = new ForceGraph3D(box, {controlType: 'orbit'})
    .backgroundColor(pal.bg)
    .showNavInfo(false)
    .graphData({nodes: hubs.concat(papers), links})
    .nodeRelSize(3.2)
    .nodeResolution(8)
    .nodeOpacity(0.92)
    .nodeVal(nodeVal)
    .nodeColor(nodeColor)
    .nodeLabel(n => n.hub ? `<b>${esc(n.label)}</b><br>${n.size} papers, click to explore`
                          : `<b>${esc(n.t)}</b><br>${meta(n)}`)
    .linkColor(l => linkTouches(l) ? pal.fresh : pal.link)
    .linkOpacity(0.35)
    .linkWidth(l => linkTouches(l) ? 1.2 : 0)
    .linkVisibility(l => !l.hub || linkTouches(l) || (!sel && !chatting()))
    .enableNodeDrag(false)
    .warmupTicks(10)
    .cooldownTicks(120)
    .onNodeClick(n => n.hub ? openTopic(n.g) : openPaper(n.i))
    .onBackgroundClick(() => clear());
  root.graph = () => ({graph: Graph, selected: sel});  // for tests and the browser console
  Graph.d3Force('link').distance(l => l.hub ? 70 : 22).strength(l => l.hub ? 0.06 : 0.25 + (l.w || 0) * 0.3);
  Graph.d3Force('charge').strength(-14);
  // the camera distance at which every node is in view, looking at their middle from direction v (a unit vector),
  // and that middle. Measured on both sides of the frame, since the band is far wider than it is high.
  const fitFrom = (nodes, v, mid) => {
    const W = Math.max(1, box.clientWidth), H = Math.max(1, box.clientHeight);
    const tan = Math.tan((Graph.camera().fov || 40) * Math.PI / 360), room = Math.max(0.5, 1 - 56 / H);
    const rl = Math.hypot(v[2], v[0]) || 1, r = [v[2] / rl, 0, -v[0] / rl];  // world up × v
    const u = [v[1] * r[2] - v[2] * r[1], v[2] * r[0] - v[0] * r[2], v[0] * r[1] - v[1] * r[0]];
    let dist = 0;
    for (const n of nodes) {
      const d = [n.x - mid.x, n.y - mid.y, n.z - mid.z], dot = w => d[0] * w[0] + d[1] * w[1] + d[2] * w[2];
      dist = Math.max(dist, dot(v) + Math.abs(dot(u)) / (tan * room), dot(v) + Math.abs(dot(r)) / (tan * W / H * 0.94));
    }
    return dist;
  };
  const middle = nodes => {
    const at = k => { const l = nodes.map(n => n[k]); return (l.reduce((a, b) => Math.min(a, b)) + l.reduce((a, b) => Math.max(a, b))) / 2; };
    return {x: at('x'), y: at('y'), z: at('z')};
  };
  const lookAt = (mid, v, dist, t) => Graph.cameraPosition(
    {x: mid.x + v[0] * dist, y: mid.y + v[1] * dist, z: mid.z + v[2] * dist}, mid, ms(t));
  // the whole map, from the side where it fills the frame best: in the slim band that is where it looks flattest
  const overview = (t = 900) => {
    const nodes = hubs.concat(papers.filter(p => !p.ghost)), mid = middle(nodes);
    let best = null;
    for (const up of [0, 25, 50, 75]) for (let turn = 0; turn < 180; turn += 30) {
      const a = up * Math.PI / 180, b = turn * Math.PI / 180;
      const v = [Math.cos(a) * Math.sin(b), Math.sin(a), Math.cos(a) * Math.cos(b)], dist = fitFrom(nodes, v, mid);
      if (!best || dist < best.dist * 0.97) best = {v, dist};
    }
    lookAt(mid, best.v, best.dist, t);
  };
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
  const ms = t => calm.matches ? 0 : t;
  overview(0);
  let fitted = false;
  Graph.onEngineStop(() => {
    if (fitted) return;
    fitted = true;
    if (chat) {
      const open = sel, cite = waiting;  // picked while the map was still settling: keep it open
      showChat();
      if (cite) openCited(cite); else if (open) { open.hub ? openTopic(open.g) : openPaper(open.i); }
    } else overview();
  });
  const repaint = () => { Graph.nodeVal(nodeVal).nodeColor(nodeColor).linkColor(Graph.linkColor()).linkWidth(Graph.linkWidth()).linkVisibility(Graph.linkVisibility()); };

  // fly to a node; with the card open, slide the view so the node sits in the part the card leaves free
  // (beside the card on a wide map, above it on a narrow one, where the card fills the lower part)
  const beside = () => !root.classList.contains('narrow');
  const fly = n => {
    const d = n.hub ? 340 : 170, r = Math.hypot(n.x, n.y, n.z);
    const to = r > 1 ? {x: n.x * (1 + d / r), y: n.y * (1 + d / r), z: n.z * (1 + d / r)} : {x: n.x, y: n.y, z: n.z + d};
    const at = {x: n.x, y: n.y, z: n.z};
    if (!card.hidden) {
      const W = box.clientWidth, H = box.clientHeight, cam = Graph.camera();
      const f = [n.x - to.x, n.y - to.y, n.z - to.z].map(v => v / d);
      let rt = [-f[2], 0, f[0]];  // right = forward × world up
      const rl = Math.hypot(...rt) || 1;
      rt = rt.map(v => v / rl);
      const up = [rt[1] * f[2] - rt[2] * f[1], rt[2] * f[0] - rt[0] * f[2], rt[0] * f[1] - rt[1] * f[0]];
      const halfH = d * Math.tan((cam.fov || 40) * Math.PI / 360), halfW = halfH * W / H;
      const [dir, amount] = beside() ? [rt, halfW * (card.offsetWidth + 20) / W]
                                     : [up.map(v => -v), halfH * (card.offsetHeight + 10) / H];
      for (const p of [to, at]) { p.x += dir[0] * amount; p.y += dir[1] * amount; p.z += dir[2] * amount; }
    }
    Graph.cameraPosition(to, at, ms(1100));
  };
  const paperBtn = i => `<li><button type="button" data-i="${i}">${esc(P[i].t)}</button><span>${meta(P[i])}</span></li>`;
  const show = html => { card.innerHTML = `<button type="button" class="nv-map-x" aria-label="Close">×</button>${html}`; card.hidden = false; };
  function openPaper(i) {
    const p = papers[i];
    sel = p; lit = new Set([p.id, 't' + p.g, ...near[i].map(x => x[0])]);
    repaint();
    const nb = near[i].slice(0, 8), num = cur.get(p.id);
    show(`<button type="button" class="nv-map-kicker nv-dot" style="--c:${topicVar(p.g)}" data-g="${p.g}">${esc(T[p.g] ? T[p.g].label : '')}</button>
      <a class="nv-map-title" href="${esc(p.u)}" target="_blank" rel="noopener">${esc(p.t)}</a>
      <p class="nv-map-meta">${meta(p)}</p>
      ${num ? `<p class="nv-map-meta">Reference [${num}] in this answer</p>` : ''}
      ${p.ghost ? '<p class="nv-map-meta">Not part of the map: placed here for this chat, next to its closest papers.</p>' : ''}
      <p class="nv-map-sub">${nb.length ? 'Nearby papers' : 'No paper sits close to this one'}</p>
      <ol>${nb.map(x => paperBtn(x[0])).join('')}</ol>`);
    fly(p);
  }
  function openTopic(g) {
    if (!T[g]) return;
    const h = hubs[g];
    sel = h; lit = new Set([h.id, ...members[g]]);
    repaint();
    show(`<p class="nv-map-kicker nv-dot" style="--c:${topicVar(g)}">Topic</p><p class="nv-map-title">${esc(T[g].label)}</p>
      <p class="nv-map-meta">${T[g].size} papers, most upvoted and newest first</p>
      <ol>${members[g].slice(0, 10).map(paperBtn).join('')}</ol>`);
    fly(h);
  }
  function clear() { sel = null; lit = null; card.hidden = true; repaint(); }
  card.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.classList.contains('nv-map-x')) return clear();
    if (b.dataset.i) openPaper(+b.dataset.i);
    else if (b.dataset.g) openTopic(+b.dataset.g);
  });
  root.querySelector('.nv-map-reset').addEventListener('click', () => { clear(); overview(); });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape' || e.defaultPrevented || document.querySelector(':popover-open')) return;
    if (!card.hidden) clear(); else if (root.classList.contains('big')) resize(false);
  });
  // slim by default, so the chat fits under it; Expand gives it most of the window
  const sizer = root.querySelector('.nv-map-size');
  function resize(big) {
    root.classList.toggle('big', big);
    sizer.textContent = big ? 'Collapse' : 'Expand'; sizer.setAttribute('aria-expanded', big);
    fit();
    if (sel) fly(sel); else if (fitted && !lit) { if (cur.size) frame([...cur.keys()].map(id => papers[id])); else overview(); }
    root.scrollIntoView({block: 'nearest', behavior: calm.matches ? 'auto' : 'smooth'});
  }
  sizer.addEventListener('click', () => resize(!root.classList.contains('big')));

  // ---- the chat's focus: the server leaves a small JSON after every answer (chat_view.focus_payload)
  let chat = null, activeTurn = 0, waiting = null;
  const byUrl = new Map(papers.map(p => [p.u, p]));
  const numsEl = document.createElement('div');
  numsEl.className = 'nv-map-labels'; labelsEl.after(numsEl);
  let numEls = [];
  let seenFocus = '';
  const readChat = () => {  // null unless the server sent something new: a spinner redraw also wakes the observer
    const el = document.querySelector('.nv-map-focus');
    if (!el || !el.value || el.value === seenFocus) return null;
    seenFocus = el.value;
    try { return JSON.parse(seenFocus); } catch (e) { console.error(e); return null; }
  };
  // a reference the map does not hold (a blog post, a live arXiv find): a point beside its nearest papers
  function addGhosts(refs) {
    const fresh = refs.filter(r => !byUrl.has(r.u) && r.near && r.near.some(u => byUrl.has(u)));
    if (!fresh.length) return;
    for (const r of fresh) {
      const nb = r.near.map(u => byUrl.get(u)).filter(Boolean), i = papers.length, a = i * 2.4;
      const mid = k => nb.reduce((s, p) => s + p[k], 0) / nb.length;
      const g = {id: i, i, t: r.t, u: r.u, s: r.s, d: r.d, v: r.v || 0, g: nb[0].g, ghost: true,
                 x: mid('x') + 12 * Math.cos(a), y: mid('y') + 12 * Math.sin(a), z: mid('z') + 6};
      papers.push(g); P.push(g); byUrl.set(r.u, g);
      near.push(nb.map(p => [p.i, 1]));
      nb.forEach(p => links.push({source: g, target: p, w: 1}));
    }
    // pin what has settled, so adding points never makes the map jump
    for (const n of hubs.concat(papers)) { n.fx = n.x; n.fy = n.y; n.fz = n.z; }
    Graph.graphData({nodes: hubs.concat(papers), links});
  }
  // look at a set of nodes from the side the camera is already on, close enough to fill the view
  function frame(nodes) {
    if (!nodes.length) return;
    const mid = middle(nodes), at = Graph.camera().position;
    const v = [at.x - mid.x, at.y - mid.y, at.z - mid.z], len = Math.hypot(...v) || 1, dir = v.map(k => k / len);
    lookAt(mid, dir, Math.max(150, fitFrom(nodes, dir, mid)), 1100);
  }
  function showChat() {
    const turns = chat ? chat.turns : [];
    if (fitted) addGhosts(turns.flatMap(t => t.refs));  // before the first layout settles only colours change
    cur = new Map(); trail = new Set(); curHubs = new Set();
    for (const t of turns) for (const r of t.refs) {
      const p = byUrl.get(r.u);
      if (!p) continue;
      if (t.turn === activeTurn) { cur.set(p.id, r.n); curHubs.add('t' + p.g); } else trail.add(p.id);
    }
    cur.forEach((n, id) => trail.delete(id));
    numsEl.innerHTML = '';
    numEls = [...cur].map(([id, n]) => {
      const p = papers[id], el = document.createElement('button');
      el.type = 'button'; el.className = 'nv-map-num' + (p.ghost ? ' ghost' : ''); el.textContent = n; el.title = p.t;
      el.tabIndex = -1;
      el.style.setProperty('--c', topicVar(p.g));
      el.addEventListener('click', () => openPaper(p.i));
      numsEl.appendChild(el);
      return [p, el];
    });
    clear();
    if (!fitted) return;
    if (cur.size) frame([...cur.keys()].map(id => papers[id]));
    else if (!trail.size) overview();
  }
  function followChat() {
    const next = readChat();
    if (!next) return;
    const same = chat && chat.session === next.session && chat.turns.length === next.turns.length;
    if (same && activeTurn === next.active) return;
    if (!chat && !next.turns.length) return;
    chat = next; activeTurn = next.active;
    showChat();
  }
  // characterData too: Gradio updates the text of the existing element instead of replacing it
  new MutationObserver(followChat).observe(document.querySelector('.nv-focus') || document.body,
                                           {childList: true, characterData: true, subtree: true});
  function openCited(cite) {
    if (!chat) return;
    waiting = fitted ? null : cite;
    const t = chat.turns.find(x => x.turn === cite.turn), r = t && t.refs.find(x => x.n === cite.n);
    if (activeTurn !== cite.turn && t) { activeTurn = cite.turn; showChat(); }
    const p = r && byUrl.get(r.u);
    if (p) openPaper(p.i);
  }
  document.addEventListener('nv-cite', e => openCited(e.detail));

  // topic names float over their hubs as HTML, so they stay crisp and clickable
  const rank = T.map((t, g) => g).sort((a, b) => T[b].size - T[a].size);
  const labelEls = T.map((t, g) => {
    const el = document.createElement('button');
    el.type = 'button'; el.className = 'nv-map-label nv-dot'; el.textContent = t.label; el.tabIndex = -1;
    el.style.setProperty('--c', topicVar(g));
    el.addEventListener('click', () => openTopic(g));
    labelsEl.appendChild(el);
    return el;
  });
  const top = new Set(rank.slice(0, 14));
  const sizes = [];  // each name's width and height, measured once it is first shown
  const bar = root.querySelector('.nv-map-bar');
  let barEnd = 0;
  const place = () => {
    const cam = Graph.camera(), f = cam.position.clone(), W = box.clientWidth, H = box.clientHeight;
    cam.getWorldDirection(f);
    const taken = [[0, 0, barEnd, 48]];  // the buttons; then every name placed so far
    // the open topic first, then the largest: a name that would cover one already placed is left out
    const open = sel && sel.hub ? [sel.g] : [];
    for (const g of open.concat(rank)) {
      if (g === open[0] && taken.length > 1) continue;
      const h = hubs[g];
      const el = labelEls[g], dx = h.x - cam.position.x, dy = h.y - cam.position.y, dz = h.z - cam.position.z;
      const dist = Math.hypot(dx, dy, dz);
      const keep = (dx * f.x + dy * f.y + dz * f.z) > 0 && (lit || !chatting() ? (top.has(g) || dist < 520 || sel === h) && !(lit && !lit.has(h.id)) : curHubs.has(h.id));
      if (!keep) { el.style.display = 'none'; continue; }
      const s = Graph.graph2ScreenCoords(h.x, h.y, h.z);
      el.style.display = '';
      if (!sizes[g] || !sizes[g][0]) sizes[g] = [el.offsetWidth, el.offsetHeight];
      const [w, t] = sizes[g], x = Math.max(4, Math.min(W - w - 4, s.x - w / 2)), y = s.y - 1.5 * t;
      if (s.x < 0 || s.x > W || y < 0 || s.y > H || taken.some(b => x < b[2] + 4 && x + w > b[0] - 4 && y < b[3] + 2 && y + t > b[1] - 2)) {
        el.style.display = 'none'; continue;
      }
      taken.push([x, y, x + w, y + t]);
      el.style.transform = `translate(${x}px, ${y}px)`;
      el.style.opacity = Math.max(0.45, Math.min(1, 1.5 - dist / 1800)).toFixed(2);
    }
    for (const [p, el] of numEls) {
      const ahead = (p.x - cam.position.x) * f.x + (p.y - cam.position.y) * f.y + (p.z - cam.position.z) * f.z > 0;
      el.style.display = ahead && !(lit && !lit.has(p.id)) ? '' : 'none';
      if (!ahead) continue;
      const s = Graph.graph2ScreenCoords(p.x, p.y, p.z);
      el.style.transform = `translate(${s.x}px, ${s.y}px) translate(-50%, -50%)`;
    }
  };
  let running = true;
  const loop = () => { if (running) place(); requestAnimationFrame(loop); };
  loop();

  // size to the box; pause drawing while the map is hidden or scrolled away
  const fit = () => {
    if (!box.clientWidth) return;
    root.classList.toggle('narrow', root.clientWidth < 620);
    sizes.length = 0;
    barEnd = bar.lastElementChild.offsetLeft + bar.lastElementChild.offsetWidth + 16;
    Graph.width(box.clientWidth).height(box.clientHeight);
  };
  new ResizeObserver(fit).observe(box); fit();
  new IntersectionObserver(([e]) => {
    running = e.isIntersecting;
    running ? Graph.resumeAnimation() : Graph.pauseAnimation();
  }).observe(root);
  followChat();  // a chat may have answered while the map was loading
  const recolour = () => { readPalette(); Graph.backgroundColor(pal.bg); repaint(); };
  new MutationObserver(recolour).observe(document.body, {attributes: true, attributeFilter: ['class']});
  new MutationObserver(recolour).observe(document.documentElement,
                                         {attributes: true, attributeFilter: ['class', 'data-nv-theme']});
})();
"""

MERMAID_HEAD = '<script src="https://cdn.jsdelivr.net/npm/mermaid@11.12.0/dist/mermaid.min.js"></script>'
MERMAID_JS = r"""
(() => {
  const root = element.querySelector('.nv-mermaid');
  if (!root || root.dataset.wired) return;
  root.dataset.wired = '1';
  const srcEl = root.querySelector('.nv-mermaid-src');
  const out = root.querySelector('.nv-mermaid-svg');
  const src = srcEl ? srcEl.value.trim() : '';
  if (!src || !out) return;
  let lastTheme = null;
  let seq = 0;
  const render = async () => {
    if (!root.offsetParent) return;  // wait until the About tab is visible so SVG bounding boxes are non-zero
    for (let i = 0; i < 40 && typeof mermaid === 'undefined'; i++) await new Promise(r => setTimeout(r, 150));
    if (typeof mermaid === 'undefined') return;  // keeps the readable <pre> fallback visible
    const dark = document.documentElement.classList.contains('dark') || document.body.classList.contains('dark');
    const th = dark ? 'dark' : 'default';
    if (th === lastTheme && out.querySelector('svg')) return;
    lastTheme = th;
    try {
      mermaid.initialize({startOnLoad: false, theme: th, securityLevel: 'loose', flowchart: {useMaxWidth: true}});
      const {svg} = await mermaid.render('nv-mmd-' + (++seq) + '-' + Math.random().toString(36).slice(2, 7), src);
      out.innerHTML = svg;
    } catch (e) {
      console.error('Mermaid render failed:', e);
    }
  };
  new IntersectionObserver(([e]) => { if (e.isIntersecting) render(); }).observe(root);
  new MutationObserver(() => render()).observe(document.documentElement, {attributes: true, attributeFilter: ['class', 'data-nv-theme']});
  new MutationObserver(() => render()).observe(document.body, {attributes: true, attributeFilter: ['class']});
  render();
})();
"""
_MERMAID_BLOCK_RE = re.compile(r"```mermaid\s*\n(.*?)```", re.S)


def split_about_mermaid(md: str) -> list[tuple[str, str]]:
    """Split markdown into ('md', ...) and ('mermaid', ...) segments so Gradio can render Mermaid as SVG."""
    parts: list[tuple[str, str]] = []
    pos = 0
    for m in _MERMAID_BLOCK_RE.finditer(md):
        before = md[pos:m.start()].strip()
        if before:
            parts.append(("md", before))
        parts.append(("mermaid", m.group(1).strip()))
        pos = m.end()
    tail = md[pos:].strip()
    if tail:
        parts.append(("md", tail))
    return parts


def mermaid_html(diagram: str) -> str:
    esc = html.escape(diagram)
    return (f'<div class="nv-mermaid" style="overflow-x:auto;padding:12px 0;">'
            f'<textarea class="nv-mermaid-src" hidden aria-hidden="true">{esc}</textarea>'
            f'<div class="nv-mermaid-svg"><pre style="font-size:12px;overflow-x:auto;">{esc}</pre></div></div>')


def map_payload_html(data: dict) -> str:
    """Embed the research map JSON in a hidden textarea delivered by demo.load (private, never in initial config)."""
    payload = html.escape(json.dumps(data, separators=(",", ":")))
    return f'<textarea class="nv-map-json" hidden aria-hidden="true">{payload}</textarea>'


# ---------------------------------------------------------------- colour: topics and themes
# The map's fields (groups of related topics, largest first) get these categorical hues in this fixed order,
# validated for colour-vision deficiency and contrast on every theme's surface with the dataviz palette script.
TOPIC_LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TOPIC_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
THEMES = [("ink", "Ink"), ("mono", "Black and white"), ("sunset", "Sunset"), ("ocean", "Ocean")]

# Each theme, light then dark. Keys are the app's tokens; theme_css() also maps them onto Gradio's variables.
_THEME_TOKENS = {
    "mono": (
        dict(paper="#FFFFFF", ink="#000000", graphite="#555555", rule="#D6D6D6", field="#FFFFFF", kept="#000000",
             on_kept="#FFFFFF", soft="#EBEBEB", dropped="#808080", map_old="#CFCFCF", map_link="#DADADA",
             map_dim="#EEEEEE", input="#BDBDBD", fill2="#F2F2F2",
             topics=["#111111", "#555555", "#333333", "#777777", "#222222", "#666666", "#444444", "#888888"],
             other="#B0B0B0"),
        dict(paper="#000000", ink="#FFFFFF", graphite="#AAAAAA", rule="#333333", field="#111111", kept="#FFFFFF",
             on_kept="#000000", soft="#262626", dropped="#8C8C8C", map_old="#3A3A3A", map_link="#2A2A2A",
             map_dim="#1A1A1A", input="#444444", fill2="#141414",
             topics=["#EEEEEE", "#999999", "#CCCCCC", "#777777", "#DDDDDD", "#888888", "#BBBBBB", "#666666"],
             other="#4D4D4D")),
    "sunset": (
        dict(paper="#FFF8E7", ink="#3B2410", graphite="#7A5A3A", rule="#F0DDB8", field="#FFFDF6", kept="#C2410C",
             on_kept="#FFFFFF", soft="#FDE6CC", dropped="#64748B", map_old="#F7D774", map_link="#EBD9B5",
             map_dim="#F5EBD6", input="#E5C995", fill2="#FCEFD2"),
        dict(paper="#1F150B", ink="#FBEBD3", graphite="#C9A98A", rule="#4A3520", field="#2A1D10", kept="#FB923C",
             on_kept="#1F150B", soft="#4A2A12", dropped="#94A3B8", map_old="#8A6A1C", map_link="#4A3620",
             map_dim="#2E2216", input="#5C4329", fill2="#2A1D10")),
    "ocean": (
        dict(paper="#F2F7FB", ink="#0B2545", graphite="#4A6283", rule="#CFE0EE", field="#FFFFFF", kept="#1D6FB8",
             on_kept="#FFFFFF", soft="#D6E8F7", dropped="#B7791F", map_old="#A9CBE8", map_link="#C6D8E8",
             map_dim="#E1EBF4", input="#B9CFE3", fill2="#E6EFF7"),
        dict(paper="#0B1726", ink="#E3EEF9", graphite="#93AECB", rule="#1F3550", field="#10203A", kept="#5AA9E6",
             on_kept="#0B1726", soft="#163A5C", dropped="#E0A84A", map_old="#1F4466", map_link="#1E3350",
             map_dim="#142438", input="#2A4766", fill2="#10203A")),
}


def _token_block(t: dict) -> str:
    v = {"--paper": t["paper"], "--ink": t["ink"], "--graphite": t["graphite"], "--rule": t["rule"],
         "--field": t["field"], "--kept": t["kept"], "--on-kept": t["on_kept"], "--dropped": t["dropped"],
         "--map-old": t["map_old"], "--map-link": t["map_link"], "--map-dim": t["map_dim"],
         # Gradio's own variables, so inputs, buttons, tabs and labels follow the theme too
         "--body-background-fill": t["paper"], "--background-fill-primary": t["paper"],
         "--block-background-fill": t["paper"], "--panel-background-fill": t["paper"],
         "--background-fill-secondary": t["fill2"], "--input-background-fill": t["field"],
         "--body-text-color": t["ink"], "--link-text-color": t["ink"], "--block-title-text-color": t["ink"],
         "--body-text-color-subdued": t["graphite"], "--block-label-text-color": t["graphite"],
         "--block-info-text-color": t["graphite"], "--border-color-primary": t["rule"],
         "--input-border-color": t["input"], "--button-secondary-border-color": t["input"],
         "--input-border-color-focus": t["kept"], "--color-accent": t["kept"],
         "--button-primary-background-fill": t["kept"], "--button-primary-background-fill-hover": t["kept"],
         "--button-primary-text-color": t["on_kept"], "--color-accent-soft": t["soft"],
         "--checkbox-label-background-fill-selected": t["soft"]}
    if "topics" in t:
        v.update({f"--topic-{i + 1}": c for i, c in enumerate(t["topics"])})
        v["--topic-other"] = t["other"]
    return "; ".join(f"{k}:{val}" for k, val in v.items())


def theme_css() -> str:
    """Light and dark blocks per theme on html[data-nv-theme]: more specific than Gradio's :root / .dark."""
    out = []
    for name, (light, dark) in _THEME_TOKENS.items():
        sel = f'html[data-nv-theme="{name}"]'
        # Gradio also copies every `.dark` rule as `.dark .gradio-container.gradio-container-x .contain` (four
        # classes), so each block also targets .contain, one notch more specific than that copy.
        out.append(f"{sel}, {sel} .gradio-container .contain {{ {_token_block(light)}; }}")
        out.append(f"{sel}.dark, {sel} .dark, {sel} .dark .gradio-container .contain, "
                   f"{sel}.dark .gradio-container .contain {{ {_token_block(dark)}; }}")
    return "\n".join(out)


def _topic_vars(colours: list[str], other: str) -> str:
    return "; ".join([f"--topic-{i + 1}:{c}" for i, c in enumerate(colours)] + [f"--topic-other:{other}"])


# The theme menu: applied before first paint from localStorage (a per-browser preference), and on change.
THEME_JS = """
(() => {
  if (window.__nvTheme) return; window.__nvTheme = true;
  const KEY = 'nv-theme', root = document.documentElement;
  let current = 'ink';
  try { current = localStorage.getItem(KEY) || 'ink'; } catch (e) {}
  const apply = v => {
    current = v || 'ink';
    if (current === 'ink') root.removeAttribute('data-nv-theme'); else root.setAttribute('data-nv-theme', current);
    document.querySelectorAll('.nv-theme-pick').forEach(s => { s.value = current; });
  };
  apply(current);
  document.addEventListener('change', e => {
    const s = e.target.closest && e.target.closest('.nv-theme-pick');
    if (!s) return;
    apply(s.value);
    try { localStorage.setItem(KEY, s.value); } catch (e) {}
  });
  // the masthead is re-rendered by the app: keep its menu showing the current theme
  new MutationObserver(() => document.querySelectorAll('.nv-theme-pick').forEach(s => {
    if (s.value !== current) s.value = current;
  })).observe(document.documentElement, {childList: true, subtree: true});
})();
"""

# Topic colour for HTML rendered on the server (references, result rows): set by build_ui from the map.
_topic_lookup: Callable[[str], tuple[str, int | None] | None] = lambda url: None


def topic_var(slot: int | None) -> str:
    return f"var(--topic-{slot + 1})" if slot is not None else "var(--topic-other)"


def _topic_tag(url: str) -> str:
    hit = _topic_lookup(url)
    if not hit:
        return ""
    label, slot = hit
    return f'<span class="nv-topic" style="--c:{topic_var(slot)}" title="Topic on the map">{html.escape(label)}</span>'


CSS = """
:root {
  --paper:#F5F7F9; --ink:#1B2440; --graphite:#5B6478; --rule:#D7DCE5; --field:#FFFFFF;
  --kept:#0F7B6C; --dropped:#B7791F;
  --map-old:#A9C9C3; --map-link:#C3CCD8; --map-dim:#DFE4EB; --on-kept:#FFFFFF;
  --serif:"Newsreader", Georgia, "Times New Roman", serif;
  %(topics_light)s;
}
.dark {
  --paper:#141B2D; --ink:#E6EAF2; --graphite:#9AA4B8; --rule:#2A3350; --field:#1B2338;
  --kept:#4FC7B4; --dropped:#E0A84A;
  --map-old:#2E5559; --map-link:#33405F; --map-dim:#232C44; --on-kept:#0E1A2B;
  %(topics_dark)s;
}
%(themes)s
.gradio-container { width:100% !important; max-width:1440px !important; margin:0 auto !important; }
.gradio-container a { color:var(--ink); text-decoration-color:var(--rule); text-underline-offset:3px; }
.gradio-container a:hover { text-decoration-color:var(--kept); }
.gradio-container a:focus-visible, .gradio-container button:focus-visible {
  outline:2px solid var(--kept); outline-offset:2px; border-radius:2px; }

/* masthead */
.nv-masthead { padding:20px 0 2px; display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 18px; }
.nv-masthead h1 { font-family:var(--serif); font-weight:500; font-size:27px; line-height:1.15;
  letter-spacing:-0.01em; color:var(--ink); margin:0; }
.nv-masthead p { font-size:15px; color:var(--graphite); margin:0; max-width:68ch; }

/* the Ask page: the map on top, the chat and its references below, split 75/25. Heights come
   from the window (--nv-win: FIT_JS sets it inside the Spaces frame, where 100vh is the whole page), never from the
   content: the page keeps its size while the chat, the references and the summaries grow inside it. */
.nv-ask-page { --band:clamp(200px, calc(var(--nv-win, 100vh) * .3), 340px); gap:16px !important; }
.nv-band { gap:0 !important; }
.nv-work { display:grid !important; grid-template-columns:minmax(0, 3fr) minmax(250px, 1fr); gap:20px !important; }
.nv-work > * { min-width:0 !important; width:auto !important; }
.dark .nv-ask-page { color-scheme:dark; }  /* dark scrollbars */
.nv-data { display:none !important; }  /* hidden data for the map's script */
.nv-work { height:clamp(400px, calc(var(--nv-win, 100vh) - var(--band) - 175px), 720px); align-items:stretch !important; }
.nv-chat { gap:10px !important; height:100%; min-height:0; flex-wrap:nowrap !important; }
.nv-chat > * { flex:0 0 auto !important; }
.nv-chat > .nv-log { flex:1 1 0 !important; min-height:0 !important; }
/* the side panel: as tall as the chat column, whatever is in it; its tabs stay put and what is under them scrolls */
.nv-side { height:100%; min-height:0; overflow:hidden; border:1px solid var(--rule); border-radius:4px;
  background:var(--field); }
.nv-side > .tabs { height:100%; min-height:0; display:flex; flex-direction:column; gap:0 !important; }
.nv-side .tab-wrapper { flex:none; padding:0 6px !important; margin:0 !important; }
.nv-side .tab-wrapper button { font-size:13px !important; padding:0 8px !important; }
.nv-side .tabitem { flex:1 1 0; min-height:0; overflow-y:auto; overscroll-behavior:contain; border:none !important;
  padding:12px 14px !important; scrollbar-width:thin; }
.nv-side .tabitem > .column { gap:10px !important; }
.nv-side-empty { font-size:14px; line-height:1.5; color:var(--graphite); margin:0; }
/* narrow windows and phones: the chat first, then the panel, then the map */
@media (max-width: 960px) {
  .nv-band { order:2; }
  .nv-work { grid-template-columns:minmax(0, 1fr); height:auto; }
  .nv-chat { height:560px; }
  .nv-side { height:440px; }
  .nv-map:not(.big) { height:320px; }  /* its controls and the paper card lie over it here */
}
.nv-chat-head { align-items:center !important; justify-content:space-between !important; flex-wrap:nowrap !important;
  gap:12px !important; }
.nv-chat-head > * { min-width:0 !important; }
.nv-chat-head > button { flex:0 0 auto !important; width:auto !important; border:1px solid var(--rule) !important;
  padding:6px 14px !important; font-size:13px; }
/* the example questions: a small panel that opens under its button, over the page */
.nv-chat-head > .nv-ex-box { flex:0 0 auto !important; width:auto !important; overflow:visible !important; }
.nv-chat-head:has(.nv-meter.full) .nv-ex-box { display:none !important; }  /* a full chat takes no more questions */
.nv-pop-open { font:inherit; font-size:13px; line-height:1.5; padding:6px 14px; border:1px solid var(--rule); border-radius:6px;
  background:var(--field); color:var(--ink); cursor:pointer; white-space:nowrap; }
.nv-pop-open:hover, .nv-pop-open[aria-expanded=true] { border-color:var(--kept); }
.nv-chat:has(.nv-ask textarea:disabled) .nv-ex-open { opacity:.5; cursor:default; }
.nv-pop { position:absolute; inset:auto; margin:0; box-sizing:border-box; width:min(400px, calc(100vw - 24px));
  max-height:min(70vh, 520px); overflow-y:auto; padding:12px 6px 6px; border:1px solid var(--rule); border-radius:6px;
  background:var(--field); color:var(--ink); box-shadow:0 10px 30px rgb(0 0 0 / .18); }
.nv-ex-pop p { margin:0 10px 6px; font-size:13px; color:var(--graphite); }
.nv-ex-pop ul { list-style:none; margin:0; padding:0; }
.nv-ex-pop li { margin:0; padding:0; border-top:1px solid var(--rule); }
.nv-ex-pop li button { display:block; width:100%; padding:10px; border:none; border-radius:4px; background:none; text-align:left;
  font-family:var(--serif); font-size:16px; font-weight:400; line-height:1.35; color:var(--ink); cursor:pointer; }
.nv-ex-pop li button:hover { background:color-mix(in srgb, var(--kept) 10%, transparent); }
.nv-pop-open:focus-visible, .nv-ex-pop li button:focus-visible { outline:2px solid var(--kept); outline-offset:-2px; }
.nv-meter { display:grid; gap:5px; font-size:13px; line-height:1.4; color:var(--graphite); }
.nv-meter .rail { height:3px; border-radius:2px; background:var(--rule); overflow:hidden; max-width:220px; }
.nv-meter .rail i { display:block; height:100%; background:var(--kept); }
.nv-meter.warn, .nv-meter.full { color:var(--ink); font-weight:600; }
.nv-meter.warn .rail i, .nv-meter.full .rail i { background:var(--dropped); }
/* takes the height the input leaves; long lines stay readable in the wide column */
.nv-log { height:auto !important; border:1px solid var(--rule) !important;
  border-radius:4px !important; background:var(--field) !important; }
.nv-log .top-panel { display:none !important; }  /* its Clear only empties the view: "New chat" ends the session */
/* the empty chat: the welcome with its one example right under it */
.nv-log .placeholder-content { justify-content:center !important; gap:18px !important; }
.nv-log .placeholder-content > * { flex:0 0 auto !important; height:auto !important; margin:0 auto !important;
  padding:0 16px !important; width:min(100%, 640px) !important; max-width:none !important; box-sizing:border-box; }
.nv-log .examples { grid-template-columns:minmax(0, 1fr) !important; }
.nv-log .message-wrap { width:100%; max-width:860px; margin-inline:auto; }
.nv-log .message, .nv-log .message * { color:var(--ink); }
.nv-composer .nv-ask { padding:0 !important; }
.nv-composer .nv-ask textarea { border:1px solid var(--rule) !important; border-radius:4px !important; }
.nv-log .message, .nv-log .message p, .nv-log .message li { font-size:16px; line-height:1.55; }
.nv-log .bot, .nv-log .bot p, .nv-log .bot li { font-family:var(--serif); font-size:17px; }
.nv-log .message a[href*="#nv-cite-"] { color:var(--kept); font-weight:600; text-decoration:none; white-space:nowrap;
  font-variant-numeric:tabular-nums; padding:0 1px; border-radius:3px; }
.nv-log a[href*="#nv-cite-"]:hover { background:color-mix(in srgb, var(--kept) 14%, transparent); }
.nv-full-box { padding:14px 16px !important; border:1px solid var(--rule); border-left:3px solid var(--dropped);
  border-radius:4px; gap:12px !important; }
/* above the input: sign in first, a warning, or why the input is gone */
.nv-gate { padding:12px 16px; border:1px solid var(--rule); border-left:3px solid var(--dropped); border-radius:4px; }
.nv-gate p { font-size:15px; line-height:1.5; color:var(--ink); margin:0; }
.nv-chat:has(.nv-gate.closed) .nv-ex-box { display:none !important; }
.nv-door { gap:10px !important; }
.nv-gate-box:not(:has(.nv-gate)) { display:none !important; }  /* nothing to say: leave no gap */
.gradio-container .nv-login { align-self:flex-start; width:auto !important; flex:0 0 auto !important; }
/* at the end of the tab row, where it takes no height from the chat; on narrow windows that corner has the tabs' menu */
@media (min-width: 961px) { button.nv-login { align-self:flex-end !important; position:relative; z-index:2; margin-bottom:-46px !important; } }
.nv-full-box button.secondary { border:1px solid var(--rule) !important; }
.nv-full { font-size:15px; line-height:1.5; color:var(--ink); margin:0; }
.nv-refs-for { font-size:13px; line-height:1.4; color:var(--graphite); margin:0; overflow:hidden; overflow-wrap:anywhere;
  display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; }
.nv-refs-for q { font-family:var(--serif); font-size:14px; color:var(--ink); }
.nv-more, .nv-more button { border:1px solid var(--rule) !important; }
.nv-flush, .nv-flush .html-container { padding:0 !important; }
/* question boxes: the chat and keyword search */
.nv-ask textarea { font-family:var(--serif) !important; font-size:18px !important; line-height:1.4 !important;
  padding:14px 16px !important; }
.nv-ask .submit-button { background:var(--kept) !important; color:var(--on-kept) !important; font-weight:600;
  border-radius:6px !important; padding:0 20px !important; margin-left:10px; min-height:44px; align-self:center; }
.nv-ask .submit-button:hover { filter:brightness(.92); }
/* Gradio's grey behind form fields shows as faint lines at some display scales */
.form { background:transparent; }
.nv-filters { gap:12px !important; }
.nv-filters > button.secondary { border:1px solid var(--rule) !important; align-self:flex-start; }
.nv-hint { color:var(--graphite); font-size:15px; max-width:68ch; }

/* the sieve */
.nv-sieve { margin:0 0 4px; }
.nv-step { display:grid; grid-template-columns:1fr 4rem; align-items:center; gap:4px 10px; padding:6px 0;
  font-size:15px; color:var(--ink); }
.nv-step .nv-rail { grid-column:1 / span 2; grid-row:2; }
.nv-step .label { color:var(--graphite); }
.nv-step .count { text-align:right; font-variant-numeric:tabular-nums; font-weight:600; }
.nv-rail { position:relative; height:14px; }
.nv-rail .was { position:absolute; inset:0 auto 0 0; border:1.5px solid var(--dropped); border-radius:2px;
  opacity:.75; }
.nv-rail .kept { position:absolute; inset:0 auto 0 0; background:var(--kept); border-radius:2px; }
.nv-step.note .label { grid-column:1 / span 2; font-style:italic; font-family:var(--serif); font-size:17px; }
.nv-step.new .kept { animation:grow .6s cubic-bezier(.2,.7,.2,1) both; transform-origin:left; }
@keyframes grow { from { transform:scaleX(0); } to { transform:scaleX(1); } }
@media (prefers-reduced-motion: reduce) { .nv-step.new .kept { animation:none; } }
.nv-sieve details { margin-top:8px; font-size:13px; color:var(--graphite); }
.nv-sieve details summary { cursor:pointer; font-size:15px; }
.nv-sieve details ol { padding-left:20px; overflow-wrap:anywhere; }
.nv-steps-empty { font-size:15px; color:var(--graphite); }
.nv-steps-empty ol { padding-left:20px; margin:8px 0 0; }
.nv-steps-empty li { margin:4px 0; }
.nv-legend { font-size:13px; color:var(--graphite); margin-top:4px; }
.nv-legend i { display:inline-block; width:18px; height:8px; vertical-align:middle; margin:0 4px 0 0;
  border-radius:2px; }
.nv-legend .k { background:var(--kept); }
.nv-legend .d { border:1.5px solid var(--dropped); margin-left:12px; }

/* inline guardrails & PII verdict card under the sieve */
.nv-guard { margin:14px 0 8px; padding:10px 12px; border:1px solid var(--rule); border-radius:4px;
  background:var(--field); font-size:13px; line-height:1.45; color:var(--ink); }
.nv-guard-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:6px; }
.nv-guard-title { font-size:12px; font-weight:600; letter-spacing:.05em; text-transform:uppercase; color:var(--graphite); }
.nv-guard-pill { display:inline-block; padding:1px 8px; border-radius:999px; font-size:12px; font-weight:600; }
.nv-guard-pill.ok { color:var(--kept); background:color-mix(in srgb, var(--kept) 14%, transparent); }
.nv-guard-pill.warn { color:var(--dropped); background:color-mix(in srgb, var(--dropped) 16%, transparent); }
.nv-guard-pill.bad { color:var(--dropped); border:1.5px solid var(--dropped); background:color-mix(in srgb, var(--dropped) 12%, transparent); }
.nv-guard-list { list-style:none; margin:0; padding:0; display:grid; gap:3px; }
.nv-guard-list li { display:flex; justify-content:space-between; gap:8px; }
.nv-guard-list .k { color:var(--graphite); flex:none; }
.nv-guard-list .v { text-align:right; overflow-wrap:anywhere; }
.nv-guard-checks { margin-top:8px; padding-top:6px; border-top:1px solid var(--rule); font-size:12px; }
.nv-guard-checks summary { cursor:pointer; color:var(--graphite); }
.nv-guard-checks ul { list-style:none; margin:6px 0 0; padding:0; display:grid; gap:4px; }
.nv-guard-checks li { display:flex; justify-content:space-between; gap:8px; align-items:baseline; }

/* guardrails catalog (Technical, Ethical, Operational pillars) */
.nv-catalog { margin:0 0 18px; border:1px solid var(--rule); border-radius:4px; background:var(--field); padding:10px 14px; }
.nv-catalog > summary { cursor:pointer; font-weight:600; font-size:14px; color:var(--ink); }
.nv-catalog-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:16px; margin-top:12px; }
.nv-pillar h3 { font-family:var(--serif); font-size:18px; font-weight:500; margin:0 0 8px; color:var(--ink);
  padding-bottom:4px; border-bottom:1px solid var(--rule); }
.nv-rule-list { list-style:none; margin:0; padding:0; display:grid; gap:10px; }
.nv-rule-item { font-size:13px; line-height:1.45; }
.nv-rule-head { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-bottom:2px; }
.nv-rule-name { font-weight:600; color:var(--ink); }
.nv-rule-tag { font-size:11px; padding:1px 6px; border-radius:999px; border:1px solid var(--rule); color:var(--graphite); }
.nv-rule-desc { margin:0; color:var(--graphite); }

/* traces tab */
.nv-traces-stats { display:flex; flex-wrap:wrap; gap:10px 18px; margin:6px 0 12px; font-size:14px; color:var(--graphite); }
.nv-traces-stats strong { color:var(--ink); font-variant-numeric:tabular-nums; }
.nv-traces table { border-collapse:collapse; width:100%; font-size:14px; }
.nv-traces th { text-align:left; font-weight:600; color:var(--graphite); padding:6px 12px 6px 0; white-space:nowrap; }
.nv-traces td { padding:9px 12px 9px 0; border-top:1px solid var(--rule); vertical-align:top; }
.nv-traces td.prompt { max-width:340px; overflow-wrap:anywhere; font-family:var(--serif); font-size:15px; }
.nv-traces td.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.nv-users { margin:0 0 18px; }
.nv-users ul { margin:4px 0 0; padding-left:18px; }
.nv-traces details summary { cursor:pointer; font-size:12px; color:var(--graphite); }
.nv-traces details pre { margin:6px 0 0; padding:8px; max-width:420px; max-height:220px; overflow:auto;
  font-size:12px; background:var(--field); border:1px solid var(--rule); border-radius:4px; white-space:pre-wrap; }

/* answer prose */
.nv-answer { font-family:var(--serif); font-size:17px; line-height:1.55; color:var(--ink); }
.nv-answer .nv-prose { max-width:68ch; }
.nv-answer .nv-prose p, .nv-answer .nv-prose li { font-family:var(--serif) !important; font-size:17px !important;
  line-height:1.55 !important; }
.nv-answer > .nv-hint, .nv-answer .nv-hint { font-family:var(--serif); font-size:17px !important; }
.nv-answer h3 { font-family:var(--serif); font-weight:500; font-size:27px; line-height:1.2; margin:0 0 4px; }
.nv-answer .nv-prose p.nv-note { font-family:var(--body-font, inherit) !important; font-size:13px !important;
  color:var(--graphite); margin:0 0 12px; }
.nv-answer h2, .nv-answer h4 { font-family:var(--serif); font-weight:600; font-size:21px; }
.nv-answer details { margin-top:24px; font-size:15px; color:var(--graphite); }
.nv-answer details summary { cursor:pointer; font-family:var(--body-font, inherit); }

/* references under the summary */
.nv-refs { margin-top:28px; }
.nv-refs h2 { font-family:var(--serif); font-weight:500; font-size:21px; margin:0; color:var(--ink); }
.nv-refs .nv-count { font-size:13px; color:var(--graphite); margin:2px 0 10px; }
.nv-refs ol { list-style:none; padding:0; margin:0; }
.nv-refs li { display:grid; grid-template-columns:2.6rem 1fr; padding:14px 0; border-top:1px solid var(--rule); }
.nv-refs li .n { font-family:var(--serif); font-size:17px; color:var(--kept); line-height:1.35;
  font-variant-numeric:tabular-nums; }
.nv-refs .t { font-family:var(--serif); font-size:19px; line-height:1.35; font-weight:500; }
.nv-item a.t, .nv-refs a.t { display:block; padding:0 !important; text-decoration:none; color:var(--ink);
  text-align:left; }
.nv-item, .nv-refs li, .nv-step { text-align:left; }
.nv-item a.t:hover, .nv-refs a.t:hover { text-decoration:underline; text-decoration-color:var(--kept); }
.nv-item .m a.pdf { margin-left:12px; padding:0 !important; }
.nv-refs .m, .nv-item .m { font-size:13px; color:var(--graphite); margin:4px 0 0; }
.nv-refs .d { font-size:15px; line-height:1.55; margin:6px 0 0; color:var(--ink); max-width:75ch; }
.nv-refs .d .lbl { font-size:12px; font-weight:600; letter-spacing:.04em; text-transform:uppercase;
  margin-right:6px; color:var(--kept); }
.nv-refs .d.ab .lbl { color:var(--graphite); }
.nv-refs .empty, .nv-rows .empty { color:var(--graphite); font-size:15px; }
.nv-score { display:inline-block; margin-left:10px; padding:0 6px; border-radius:3px; font-weight:600;
  font-variant-numeric:tabular-nums; color:var(--kept); background:color-mix(in srgb, var(--kept) 12%, transparent); }
.nv-score.low { color:var(--ink); font-weight:500; background:transparent; border:1.5px solid var(--dropped); }
.nv-warn { margin:0 0 10px; padding:8px 12px; font-size:15px; line-height:1.5; color:var(--ink);
  border-left:3px solid var(--dropped); background:color-mix(in srgb, var(--dropped) 9%, transparent); }

/* the same references beside the chat: a title, where it is from and how well it matches; the summary opens on a click */
.nv-refs-list .nv-refs { margin-top:2px; }
.nv-refs-list .nv-refs .nv-count { font-size:12px; }
.nv-refs-list li { grid-template-columns:2rem minmax(0, 1fr); padding:10px 0; scroll-margin:8px; }
.nv-refs-list li .n, .nv-refs-list li .t { font-size:15px; line-height:1.35; overflow-wrap:anywhere; }
.nv-refs-list .m { font-size:12px; }
.nv-refs-list .nv-score { margin:5px 0 0; font-size:12px; }
.nv-refs-list li > div { display:flow-root; }
.nv-refs-list .nv-score:not(.low) { float:right; }  /* on the Summary line; a low match says more and takes its own */
.nv-refs-list details { margin-top:5px; }
.nv-refs-list summary { cursor:pointer; font-size:12px; color:var(--graphite); }
.nv-refs-list summary:hover { color:var(--ink); }
.nv-refs-list .d { font-size:14px; line-height:1.5; margin:4px 0 6px; }
.nv-refs-list .nv-topic { margin-left:0; max-width:100%; }
.nv-refs-list .nv-warn { font-size:13px; padding:7px 10px; }
.nv-refs-list li.on { background:color-mix(in srgb, var(--kept) 12%, transparent); box-shadow:-14px 0 0 color-mix(in srgb, var(--kept) 12%, transparent),
  14px 0 0 color-mix(in srgb, var(--kept) 12%, transparent), inset 0 1px 0 var(--kept); }

/* result rows (the Browse tab) */
.nv-rows { max-width:860px; }
.nv-rows .nv-count { font-size:15px; color:var(--graphite); margin:4px 0 8px; }
.nv-item { padding:14px 0; border-top:1px solid var(--rule); }
.nv-item .t { font-family:var(--serif); font-size:21px; line-height:1.3; font-weight:500; }
.nv-item .s { font-size:15px; line-height:1.55; color:var(--ink); margin:6px 0 0; max-width:75ch; }
.nv-item mark { background:color-mix(in srgb, var(--kept) 14%, transparent); color:inherit;
  padding:0; border-radius:2px; }
.nv-kind { display:inline-block; width:.9em; text-align:center; margin-right:4px; color:var(--graphite); }

/* the last days, by day (Browse with an empty box) */
.nv-day { margin-top:28px; }
.nv-day:first-of-type { margin-top:8px; }
.nv-day h2 { font-family:var(--serif); font-weight:500; font-size:21px; margin:0; padding-top:12px;
  color:var(--ink); border-top:2px solid var(--ink); }
.nv-day .nv-count { font-size:13px; margin:2px 0 4px; }
.nv-day .more { font-size:13px; color:var(--graphite); margin:10px 0 0; }

/* sources table */
.nv-sources table { border-collapse:collapse; font-size:15px; max-width:760px; width:100%; }
.nv-sources th { text-align:left; font-weight:600; color:var(--graphite); padding:6px 12px 6px 0; }
.nv-sources td { padding:7px 12px 7px 0; border-top:1px solid var(--rule); vertical-align:top; }
.nv-sources td.n { text-align:right; font-variant-numeric:tabular-nums; }
.nv-sources .nv-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:8px; }
.nv-sources .nv-dot::before { content:none; }
.nv-sources .nv-dot.ok { background:var(--kept); } .nv-sources .nv-dot.bad { background:var(--dropped); }

/* about: technical summary */
.nv-about { font-size:15px; line-height:1.55; color:var(--ink); }
.nv-about .md { max-width:none !important; }
.nv-about p, .nv-about ol, .nv-about ul, .nv-about h2, .nv-about h3 { max-width:76ch; }
.nv-about h2 { font-family:var(--serif); font-weight:500; font-size:34px; line-height:1.15; margin:8px 0 12px; }
.nv-about h3 { font-family:var(--serif); font-weight:500; font-size:27px; line-height:1.2; margin:40px 0 10px; }
.nv-about p, .nv-about li { font-size:15px !important; }
.nv-about table { display:block; overflow-x:auto; width:100%; border-collapse:collapse !important;
  border:none !important; margin:8px 0 4px; font-size:14px; }
.nv-about th, .nv-about td { border:none !important; border-bottom:1px solid var(--rule) !important;
  background:transparent !important; text-align:left; vertical-align:top; }
.nv-about th { font-weight:600; color:var(--graphite); padding:8px 18px 8px 0 !important; white-space:nowrap; }
.nv-about td { padding:12px 18px 12px 0 !important; }
.nv-about td:nth-child(1) { width:16%; min-width:150px; }
.nv-about td:nth-child(2) { width:22%; min-width:180px; color:var(--graphite); }
.nv-about td:nth-child(3) { width:42%; min-width:300px; }
.nv-about td:nth-child(4) { width:20%; min-width:170px; font-size:13px; color:var(--graphite); }
.nv-about tr, .nv-about thead, .nv-about tbody { border:none !important; background:transparent !important; }
.nv-about code { font-size:.9em; background:color-mix(in srgb, var(--rule) 45%, transparent); padding:0 4px;
  border-radius:3px; white-space:normal; word-break:break-word; }

/* the stats on top of the Browse tab: two numbers, then papers per day, coloured on the map's own recency ramp */
.nv-stats { display:grid; grid-template-columns:minmax(260px, 1fr) 3fr; gap:6px 32px; }
.nv-stats > dl { grid-row:1 / span 2; align-self:center; }
.nv-stats dl { display:grid; grid-template-columns:1fr 1fr; gap:0 14px; margin:0; }
.nv-stats dt { font-size:12px; line-height:1.4; color:var(--graphite); }
.nv-stats dd { margin:0; font-family:var(--serif); font-size:27px; line-height:1.2; font-weight:500; color:var(--ink);
  font-variant-numeric:tabular-nums; }
.nv-stats dd.by { font-family:inherit; font-size:12px; font-weight:400; color:var(--graphite); }
.nv-stats-none { align-self:center; font-size:14px; line-height:1.5; color:var(--ink); margin:0; }
.nv-stats-foot { display:flex; align-items:center; justify-content:space-between; gap:8px; font-size:12px; line-height:1.35;
  color:var(--graphite); }
.nv-stats-foot .nv-pop-open { padding:3px 10px; font-size:12px; }
.nv-days { width:min(320px, calc(100vw - 24px)); padding:14px 16px; }
.nv-days p { font-size:13px; line-height:1.5; margin:0 0 8px; }
.nv-days table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
.nv-days table, .nv-days tr, .nv-days td, .nv-days th { border:none !important; }
.nv-days td, .nv-days th { padding:3px 10px 3px 0 !important; text-align:left; border-top:1px solid var(--rule) !important; }
.nv-chart { position:relative; }
.nv-bars { position:relative; display:flex; align-items:flex-end; gap:3px; height:56px;
  border-bottom:1px solid var(--graphite); }
.nv-bar { position:relative; flex:1 1 0; height:100%; display:flex; align-items:flex-end; outline:none; }
.nv-bar[data-nv-day] { cursor:pointer; }
.nv-bar i { display:block; width:100%; border-radius:2px 2px 0 0; min-height:0;
  background:color-mix(in srgb, var(--kept) var(--tone, 100%), var(--map-old)); }
.nv-bar.today i { opacity:.55; }
.nv-bar.on i { outline:2px solid var(--ink); outline-offset:1px; }
.nv-bar:hover i { outline:1.5px solid var(--ink); outline-offset:1px; }
.nv-bar:focus-visible { outline:2px solid var(--kept); outline-offset:2px; border-radius:2px; }
.nv-bar .tip { display:none; position:absolute; bottom:calc(100% + 6px); left:50%; transform:translateX(-50%);
  z-index:3; width:max-content; max-width:220px; padding:6px 9px; border-radius:4px; font-size:13px;
  line-height:1.4; background:var(--ink); color:var(--paper); pointer-events:none; }
.nv-bar:first-child .tip, .nv-bar:nth-child(2) .tip, .nv-bar:nth-child(3) .tip { left:0; transform:none; }
.nv-bar:nth-last-child(-n+3) .tip { left:auto; right:0; transform:none; }
.nv-bar:hover .tip, .nv-bar:focus-visible .tip { display:block; }
.nv-xlabs { display:flex; justify-content:space-between; gap:8px; margin-top:4px; font-size:12px;
  color:var(--graphite); }
.nv-map { position:relative; height:var(--band); border:1px solid var(--rule); border-radius:4px; overflow:hidden;
  background:var(--paper); }
.nv-map.big { height:clamp(420px, calc(var(--nv-win, 100vh) * .7), 640px); }
.nv-map-canvas { position:absolute; inset:0; }
.nv-map-labels { position:absolute; inset:0; pointer-events:none; overflow:hidden; }
.nv-map-label { position:absolute; left:0; top:0; pointer-events:auto; cursor:pointer; white-space:nowrap;
  max-width:calc(100% - 8px); overflow:hidden; text-overflow:ellipsis;
  font-size:12px; font-weight:600; letter-spacing:.01em; color:var(--ink); padding:2px 7px; border-radius:3px;
  border:none; background:color-mix(in srgb, var(--paper) 78%, transparent); }
.nv-map-label:hover { color:var(--kept); }
.nv-map-num { position:absolute; left:0; top:0; pointer-events:auto; cursor:pointer; min-width:22px; height:22px;
  padding:0 5px; border-radius:999px; border:2px solid var(--c); background:var(--paper); color:var(--ink);
  font-size:12px; line-height:18px; font-weight:700; font-variant-numeric:tabular-nums; }
.nv-map-num.ghost { border-style:dashed; }
.nv-map-num:hover { background:var(--c); color:var(--paper); }
.nv-map-bar { position:absolute; top:10px; left:10px; right:10px; display:flex; align-items:center; gap:8px; z-index:2;
  pointer-events:none; }
.nv-map-bar > * { pointer-events:auto; }
.nv-map-bar button, .nv-ex-open { margin:0 !important; }
.nv-map-reset, .nv-map-size { font-size:13px; padding:6px 12px; border:1px solid var(--rule); border-radius:4px;
  background:var(--field); color:var(--ink); cursor:pointer; white-space:nowrap; }
.nv-map-hint { position:absolute; left:10px; bottom:8px; margin:0; font-size:12px; color:var(--graphite);
  pointer-events:none; z-index:2; }
/* .narrow is set by the script from the map's own width */
.nv-map.narrow .nv-map-hint { display:none; }
.nv-map-msg { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; margin:0;
  font-family:var(--serif); font-size:17px; color:var(--graphite); text-align:center; padding:24px; }
.nv-map-msg[hidden] { display:none; }
.nv-map-card { position:absolute; top:10px; right:10px; bottom:10px; width:min(340px, calc(100% - 20px));
  overflow-y:auto; z-index:3; padding:14px 16px; border:1px solid var(--rule); border-radius:4px; text-align:left;
  background:color-mix(in srgb, var(--paper) 94%, transparent); }
.nv-map-card[hidden] { display:none; }
.nv-map.narrow .nv-map-card { top:auto; width:auto; left:10px; height:62%; }  /* no room beside it: a bottom sheet */
.nv-map-x { position:absolute; top:6px; right:8px; border:none; background:none; font-size:20px; line-height:1;
  color:var(--graphite); cursor:pointer; padding:4px; }
.nv-map-kicker { display:block; font-size:13px; font-weight:600; color:var(--ink); margin:0 24px 4px 0; padding:0; border:none; background:none; text-align:left; cursor:pointer; }
p.nv-map-kicker { cursor:default; }
.nv-map-title { display:block; font-family:var(--serif); font-size:19px; line-height:1.3; font-weight:500;
  color:var(--ink); margin:0 20px 0 0; text-decoration:none; text-align:left; padding:0 !important; }
a.nv-map-title:hover { text-decoration:underline; text-decoration-color:var(--kept); }
.nv-map-meta { font-size:13px; color:var(--graphite); margin:4px 0 0; }
.nv-map-sub { font-size:13px; font-weight:600; color:var(--graphite); margin:14px 0 4px; }
.nv-map-card ol { list-style:none; padding:0; margin:6px 0 0; }
.nv-map-card li { padding:7px 0; border-top:1px solid var(--rule); }
.nv-map-card li button { display:block; text-align:left; border:none; background:none; padding:0; cursor:pointer;
  font-family:var(--serif); font-size:15px; line-height:1.35; color:var(--ink); }
.nv-map-card li button:hover { color:var(--kept); }
.nv-map-card li span { display:block; font-size:12px; color:var(--graphite); margin-top:2px; }
.nv-map:not(.big) .nv-map-title { font-size:16px; }
.nv-map .scene-tooltip { font-family:inherit; font-size:13px; line-height:1.4; max-width:320px; white-space:normal;
  padding:6px 9px; border-radius:4px; background:var(--ink) !important; color:var(--paper) !important; }

/* topic colours: a dot in the topic's colour beside its name; the text itself stays in ink */
.nv-dot::before { content:""; display:inline-block; width:.62em; height:.62em; border-radius:50%;
  background:var(--c, var(--topic-other)); margin-right:.45em; vertical-align:.06em; flex:none; }
.nv-topic { display:inline-flex; align-items:center; margin-left:10px; padding:0 7px 0 6px; border-radius:999px;
  font-size:12px; line-height:1.6; color:var(--ink); white-space:nowrap; max-width:22em; overflow:hidden;
  text-overflow:ellipsis; background:color-mix(in srgb, var(--c) 14%, transparent); }
.nv-topic::before { content:""; width:7px; height:7px; border-radius:50%; background:var(--c); margin-right:5px;
  flex:none; }
.nv-theme { margin-left:auto; display:flex; align-items:center; gap:8px; font-size:13px; color:var(--graphite); }
.nv-theme select { font:inherit; font-size:13px; color:var(--ink); background:var(--field); padding:4px 8px;
  border:1px solid var(--rule); border-radius:4px; cursor:pointer; }
.nv-theme select:focus-visible { outline:2px solid var(--kept); outline-offset:2px; }

/* the past chats, in the side panel */
button.nv-hist-clear { border:1px solid var(--rule) !important; padding:3px 10px !important; font-size:13px; }
.nv-hist-empty { font-size:13px; color:var(--graphite); margin:4px 0 0; }
.nv-hist details { margin:2px 0; }
.nv-hist summary { cursor:pointer; font-size:14px; font-weight:600; color:var(--graphite); padding:6px 0;
  list-style-position:inside; }
.nv-hist summary .n { font-weight:400; margin-left:4px; font-variant-numeric:tabular-nums; }
.nv-hist ul { list-style:none; margin:0 0 6px; padding:0; }
.nv-hist-q { display:grid; grid-template-columns:1fr auto; gap:8px; align-items:baseline; width:100%;
  text-align:left; background:none; border:none; border-left:2px solid transparent; cursor:pointer;
  padding:5px 4px 5px 10px; color:var(--ink); }
.nv-hist-q .q { font-family:var(--serif); font-size:15px; font-weight:400; line-height:1.35; overflow:hidden;
  display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; }
.nv-hist-q .t { font-size:12px; color:var(--graphite); font-variant-numeric:tabular-nums; white-space:nowrap; }
.nv-hist-q:hover .q { text-decoration:underline; text-decoration-color:var(--kept); text-underline-offset:3px; }
.nv-hist-q.on { border-left-color:var(--kept); background:color-mix(in srgb, var(--kept) 8%, transparent); }
.nv-hist-q:focus-visible { outline:2px solid var(--kept); outline-offset:1px; }

/* the Post tab: pick list on the left, the editable post on the right */
.nv-desk { gap:28px !important; align-items:flex-start !important; }
.nv-post-head { font-size:15px; color:var(--graphite); margin:4px 0 8px; max-width:60ch; }
.nv-picks label { align-items:flex-start !important; width:100%; padding:8px 4px !important;
  border-top:1px solid var(--rule); border-radius:0 !important; background:transparent !important; }
.nv-picks label span { font-family:var(--serif); font-size:16px; line-height:1.4; color:var(--ink); }
.nv-picks .wrap { gap:0 !important; flex-direction:column; }
.nv-post-text textarea { font-size:15px !important; line-height:1.55 !important; }
.nv-post-view { font-size:15px; line-height:1.55; color:var(--ink); white-space:pre-wrap; overflow-wrap:anywhere;
  margin:0; padding:12px 14px; border:1px solid var(--rule); border-radius:4px; background:var(--field); }
.nv-post-view a { padding:0 !important; color:var(--ink); text-decoration:underline; text-decoration-color:var(--kept);
  text-underline-offset:3px; }
.nv-post-view a strong { font-weight:700; color:inherit; }
.nv-post-view a:hover { text-decoration-thickness:2px; }
.nv-post-view a:focus-visible { outline:2px solid var(--kept); outline-offset:2px; }
.nv-post-meta p { font-size:13px; line-height:1.5; color:var(--graphite); margin:6px 0 0; max-width:68ch; }
.nv-post-meta q { color:var(--ink); }
.nv-post-meta .over { color:var(--dropped); font-weight:600; }
/* when the panes stack, the ready-made post comes first and the list to adjust it follows */
@media (max-width: 720px) { .nv-post-out { order:-1; } }
.nv-post-actions { justify-content:flex-start !important; gap:10px !important; }
.nv-post-actions button { flex:0 0 auto !important; width:auto !important; min-width:0 !important;
  border:1px solid var(--rule) !important; padding:6px 14px !important; font-size:13px; }
.nv-post-actions button:hover { border-color:var(--kept) !important; }
.nv-post-note { font-size:13px; color:var(--graphite); margin:6px 0 0; max-width:68ch; }

@media (max-width: 640px) {
  .nv-stats { grid-template-columns:minmax(0, 1fr); gap:10px; }
  .nv-about table, .nv-about tbody, .nv-about tr, .nv-about td { display:block; width:auto !important; }
  .nv-about thead { display:none; }
  .nv-about tr { padding:12px 0; border-bottom:1px solid var(--rule) !important; }
  .nv-about td { min-width:0 !important; border:none !important; padding:2px 0 !important; }
  .nv-about td:nth-child(1) { font-size:17px; }
  .nv-about td:nth-child(3) { padding-top:6px !important; }
  .nv-masthead h1 { font-size:24px; }
  .nv-ask textarea { font-size:17px !important; }
  .nv-item .t { font-size:17px; }
}
"""
CSS = CSS.replace("%(topics_light)s", _topic_vars(TOPIC_LIGHT, "#9AA3B2")).replace(
    "%(topics_dark)s", _topic_vars(TOPIC_DARK, "#5C6680")).replace("%(themes)s", theme_css())


def outrank_gradio(css: str) -> str:
    """The stylesheet after a stronger copy of its rules, so they beat Gradio's own in any loading order.

    In the browser Gradio adds such a copy itself. With server-side rendering, which Spaces use, it does not,
    and its own styles load after ours: headings, table cells, buttons and grey text then lose the app's look.
    The copy goes first: Gradio's own copy of the phone rules has to come after it to win.
    """
    def stronger(selector: str) -> str:
        if selector.startswith(".gradio-container"):  # wins a tie, still loses to Gradio's more specific rules
            return f"html body {selector}"
        return f".gradio-container.gradio-container .contain {selector}"

    def copy(rules: str) -> str:
        out = []
        for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", rules):
            parts = [x.strip() for x in re.split(r",(?![^()]*\))", selectors)]
            # :root, .dark and the themes only set variables, on elements outside .contain
            parts = [stronger(x) for x in parts if not re.match(r":root|html|\.dark", x)]
            if parts:
                out.append(f"{', '.join(parts)} {{{body}}}")
        return "\n".join(out)

    out = []
    for at, inner, rule in re.findall(r"(@[^{}]+)\{((?:[^{}]*\{[^{}]*\})*)[^{}]*\}|([^{}@]+\{[^{}]*\})",
                                      re.sub(r"/\*.*?\*/", "", css, flags=re.S)):
        if rule:
            out.append(copy(rule))
        elif at.startswith("@media"):
            out.append(f"{at}{{\n{copy(inner)}\n}}")
    return "\n".join(x for x in out if x) + "\n" + css


CSS = outrank_gradio(CSS)


def theme() -> gr.themes.Base:
    t = gr.themes.Base(
        font=[gr.themes.GoogleFont("Hanken Grotesk"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=["ui-monospace", "monospace"],
        radius_size=gr.themes.sizes.radius_sm,
    )
    return t.set(
        body_background_fill="#F5F7F9", body_background_fill_dark="#141B2D",
        body_text_color="#1B2440", body_text_color_dark="#E6EAF2",
        body_text_color_subdued="#5B6478", body_text_color_subdued_dark="#9AA4B8",
        background_fill_primary="#F5F7F9", background_fill_primary_dark="#141B2D",
        background_fill_secondary="#EDF0F4", background_fill_secondary_dark="#1B2338",
        block_background_fill="#F5F7F9", block_background_fill_dark="#141B2D",
        block_border_width="0px", block_shadow="none", block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        panel_background_fill="#F5F7F9", panel_background_fill_dark="#141B2D",
        border_color_primary="#D7DCE5", border_color_primary_dark="#2A3350",
        input_background_fill="#FFFFFF", input_background_fill_dark="#1B2338",
        input_border_color="#C9D0DC", input_border_color_dark="#334064",
        input_border_color_focus="#0F7B6C", input_border_color_focus_dark="#4FC7B4",
        color_accent="#0F7B6C", color_accent_soft="#DDEFEC", color_accent_soft_dark="#1E3A3A",
        link_text_color="#1B2440", link_text_color_dark="#E6EAF2",
        button_primary_background_fill="#0F7B6C", button_primary_background_fill_dark="#4FC7B4",
        button_primary_background_fill_hover="#0B6457", button_primary_background_fill_hover_dark="#3DB3A0",
        button_primary_text_color="#FFFFFF", button_primary_text_color_dark="#0E1A2B",
        button_secondary_background_fill="transparent", button_secondary_background_fill_dark="transparent",
        button_secondary_border_color="#C9D0DC", button_secondary_border_color_dark="#334064",
        checkbox_label_background_fill_selected="#DDEFEC", checkbox_label_background_fill_selected_dark="#1E3A3A",
        shadow_drop="none", layout_gap="18px",
    )


def theme_vars_css(t: gr.themes.Base) -> str:
    """The theme's corner sizes and code font again, because Gradio's default :root also loads later on Spaces."""
    names = [n for n in vars(t) if n.startswith("radius_") and n != "radius_size"] + ["font_mono"]
    return "html:root { " + "; ".join(f"--{n.replace('_', '-')}:{getattr(t, n)}" for n in names) + "; }\n"


CSS += theme_vars_css(theme())


# ---------------------------------------------------------------- small formatting helpers
def human_date(iso: str) -> str:
    try:
        return parse_iso(iso).strftime("%-d %b %Y")
    except Exception:
        return iso[:10]


def ago(iso: str | None) -> str:
    if not iso:
        return "not yet"
    mins = int((datetime.now(timezone.utc) - parse_iso(iso)).total_seconds() // 60)
    if mins < 2:
        return "just now"
    if mins < 90:
        return f"{mins} minutes ago"
    hours = round(mins / 60)
    return f"{hours} hours ago" if hours < 36 else f"{round(hours / 24)} days ago"


def _meta(source: str, source_type: str, published: str, upvotes: int = 0, extra: str = "") -> str:
    kind = ('<span class="nv-kind" title="Paper" aria-label="Paper">●</span>' if source_type == "paper"
            else '<span class="nv-kind" title="Blog post or news" aria-label="Blog post or news">◆</span>')
    parts = [html.escape(source), human_date(published)]
    if upvotes:
        parts.append(f"{upvotes} upvote{'s' if upvotes != 1 else ''}")
    return f'<p class="m">{kind}{", ".join(parts)}{extra}</p>'


def masthead_html(store: CorpusStore) -> str:
    s = store.stats()
    line = ("The collection is being gathered. This takes a few minutes after the app starts." if not s["total"] else
            f"From arXiv, Hugging Face Daily Papers and AI lab blogs, updated {ago(s['last_refresh'])}.")
    options = "".join(f'<option value="{v}">{label}</option>' for v, label in THEMES)
    menu = (f'<label class="nv-theme">Theme <select class="nv-theme-pick" aria-label="Colour theme">{options}'
            f'</select></label>')
    return f'<header class="nv-masthead"><h1>AI Research Navigator</h1><p>{line}</p>{menu}</header>'


# ---------------------------------------------------------------- the stats on the Browse tab
def _week_change(week: int, prev: int) -> str:
    if not prev:
        return "the first week collected" if week else ""
    diff = week - prev
    if diff == 0:
        return "same as last week"
    pct = round(abs(diff) / prev * 100)
    return f"{'up' if diff > 0 else 'down'} {pct}% on last week"


def papers_chart(days: list[tuple[date, int, int]]) -> str:
    """Papers per publication day as HTML bars (they keep real text sizes at any width)."""
    if not days:
        return ""
    top = max(1, max(p for _, p, _ in days))
    today = days[-1][0]
    n = len(days)
    bars = []
    for i, (d, papers, posts) in enumerate(days):
        posts_line = f", {_plural(posts, 'blog post')}" if posts else ""
        label = d.strftime('%a %-d %b')
        tip = f"{label}: {_plural(papers, 'paper')}{posts_line}" + (" (so far today)" if d == today else "")
        # the same paper-to-teal ramp as the map's points, so a day looks as fresh here as on the map
        tone = round(100 * (i / (n - 1)) ** 1.5) if n > 1 else 100
        # a day with nothing published is not in the Published filter, so its bar picks nothing
        picks = (f' role="button" tabindex="0" aria-pressed="false" data-nv-day="{d.isoformat()}" '
                 f'aria-label="{tip}. Show this day"' if papers or posts else "")
        bars.append(f'<span class="nv-bar{" today" if d == today else ""}"{picks}>'
                    f'<i style="height:{max(4, 100 * papers / top) if papers else 0:.1f}%;--tone:{tone}%"></i>'
                    f'<span class="tip">{tip}</span></span>')
    xlabs = (f'<span>{days[0][0].strftime("%-d %b")}</span><span>{today.strftime("%-d %b")}</span>')
    total = sum(p for _, p, _ in days)
    best = max(days, key=lambda x: x[1])
    return (f'<div class="nv-chart" role="group" aria-label="{total:,} papers over the last {n} days, '
            f'busiest on {best[0].strftime("%-d %b")} with {best[1]:,}">'
            f'<div class="nv-bars">{"".join(bars)}</div><div class="nv-xlabs">{xlabs}</div></div>')


def _days_table(days: list[tuple[date, int, int]]) -> str:
    rows_ = "".join(f"<tr><td>{d.strftime('%a %-d %b')}</td><td>{p:,}</td><td>{b:,}</td></tr>"
                    for d, p, b in reversed(days))
    return f"<table><thead><tr><th>Day</th><th>Papers</th><th>Blog posts</th></tr></thead><tbody>{rows_}</tbody></table>"


def stats_html(stats: dict) -> str:
    """The strip on the Browse tab: the collection's size, this week's papers, and the last days as bars that filter
    the list to one day. The day-by-day numbers wait in a pop-up."""
    if not stats["total"]:
        return ('<p class="nv-hint">The collection is being gathered. Its size and the new papers per '
                'day appear here once it is ready.</p>')
    days, week = stats["days"], stats["week"]
    n = len(days)
    best = max(days, key=lambda x: x[1])
    if best[1]:
        chart = papers_chart(days)
        line = f"Busiest day: {best[0].strftime('%A %-d %B')}, with {_plural(best[1], 'paper')}."
    else:  # nothing in the window: say so plainly instead of drawing empty bars
        newest = stats.get("newest")
        since = f" The newest is from {newest.strftime('%A %-d %B')}." if newest else ""
        chart = f'<p class="nv-stats-none">No new papers in the last {n} days.{since}</p>'
        line = "The Sources tab shows when the collection was last updated."
    items = f"{_plural(stats['papers'], 'paper')} and {_plural(stats['posts'], 'blog post')}"
    details = (f'<button type="button" class="nv-pop-open" popovertarget="nv-days-pop" aria-haspopup="dialog" '
               f'aria-expanded="false">Details</button><div id="nv-days-pop" class="nv-pop nv-days" popover role="dialog" '
               f'aria-label="New papers per day"><p>{items} in the collection. {line}</p><p>By publication date; arXiv '
               f'announces nothing at weekends. In the bars, newer days have a stronger colour, like the papers on the '
               f'map.</p>{_days_table(days)}</div>')
    return (f'<section class="nv-stats" aria-label="The collection, and new papers over the last {n} days">'
            f'<dl><div><dt>In the collection</dt><dd>{stats["total"]:,}</dd></div>'
            f'<div><dt>New papers, 7 days</dt><dd>{week:,}</dd><dd class="by">{_week_change(week, stats["prev_week"])}</dd>'
            f'</div></dl>{chart}<div class="nv-stats-foot"><span>Pick a day to list it below</span>{details}</div>'
            f'</section>')


# ---------------------------------------------------------------- result rows
def row(it: NewsItem, query: str = "", chars: int = 380) -> str:
    summary = it.summary[:chars] + ("…" if len(it.summary) > chars else "")
    authors = ", ".join(it.authors[:3]) + (" and others" if len(it.authors) > 3 else "")
    extra = f", {html.escape(authors)}" if authors else ""
    if it.pdf_url:
        extra += f'<a class="pdf" href="{html.escape(it.pdf_url)}" target="_blank" rel="noopener">PDF</a>'

    return (f'<article class="nv-item"><a class="t" href="{html.escape(it.url)}" target="_blank" rel="noopener">'
            f'{highlight(it.title, query)}</a>{_meta(it.source, it.source_type, it.published, it.upvotes, extra + _topic_tag(it.url))}'
            f'<p class="s">{highlight(summary, query)}</p></article>')


def rows(items: list[NewsItem], query: str = "", count_line: str = "") -> str:
    if not items:
        return ('<div class="nv-rows"><p class="empty">Nothing matches. Try fewer words, a longer date range, '
                'or clear the source filter.</p></div>')
    head = f'<p class="nv-count">{count_line}</p>' if count_line else ""
    return f'<div class="nv-rows">{head}{"".join(row(it, query) for it in items)}</div>'


# ---------------------------------------------------------------- the last days, by day
LATEST_DAYS = 10
PER_DAY = 10  # items under each date while all days are shown
DAY_PAGE = 50
ALL_DAYS = "all"
ANY_TIME = "Any time"


def utc_day(it: NewsItem) -> date | None:
    try:
        return parse_iso(it.published).astimezone(timezone.utc).date()
    except Exception:
        return None


def day_groups(items: list[NewsItem], today: date | None = None) -> list[tuple[date, list[NewsItem]]]:
    """Items from the last LATEST_DAYS calendar days (UTC, today included), newest day first. Within a day the
    most upvoted come first, so Daily Papers picks and lab posts sit above the 0-upvote arXiv flood."""
    today = today or datetime.now(timezone.utc).date()
    first = today - timedelta(days=LATEST_DAYS - 1)
    days: dict[date, list[NewsItem]] = {}
    for it in items:
        d = utc_day(it)
        if d and first <= d <= today:
            days.setdefault(d, []).append(it)
    for day in days.values():
        day.sort(key=lambda it: (it.upvotes, it.published), reverse=True)
    return sorted(days.items(), reverse=True)


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'s' if n != 1 else ''}"


def day_heading(d: date, items: list[NewsItem]) -> str:
    papers = sum(it.source_type == "paper" for it in items)
    parts = [_plural(papers, "paper") if papers else "", _plural(len(items) - papers, "blog post")
             if len(items) > papers else ""]
    return (f'<h2>{d.strftime("%A %-d %b %Y")}</h2>'
            f'<p class="nv-count">{", ".join(p for p in parts if p)}</p>')


def latest_html(groups: list[tuple[date, list[NewsItem]]], per_day: int) -> str:
    if not groups:
        return f'<div class="nv-rows"><p class="empty">Nothing new in the last {LATEST_DAYS} days.</p></div>'
    total = sum(len(g) for _, g in groups)
    out = [f'<p class="nv-count">{total:,} papers and posts from the last {LATEST_DAYS} days, grouped by the day '
           f'they were published. Most upvoted first.</p>']
    for d, items in groups:
        more = (f'<p class="more">Showing the top {per_day} of {len(items):,}. Pick this day under Published to see '
                f'them all.</p>' if len(items) > per_day else "")
        out.append(f'<section class="nv-day">{day_heading(d, items)}'
                   f'{"".join(row(it) for it in items[:per_day])}{more}</section>')
    return f'<div class="nv-rows">{"".join(out)}</div>'


def latest_day_html(d: date | None, items: list[NewsItem], shown: int) -> str:
    if not items:
        return '<div class="nv-rows"><p class="empty">Nothing from this day matches the filters.</p></div>'
    note = f'<p class="more">Showing {min(shown, len(items)):,} of {len(items):,}.</p>'
    return (f'<div class="nv-rows"><section class="nv-day">{day_heading(d, items)}'
            f'{"".join(row(it) for it in items[:shown])}{note}</section></div>')


# ---------------------------------------------------------------- assistant outputs
REF_PAGE = 25
SEARCH_PAGE = 50
REF_SORTS = [("Relevance", "relevance"), ("Newest", "date"), ("Oldest", "oldest"), ("Most upvoted", "upvotes")]


def view_refs(refs: list[Candidate], sort: str = "relevance", source_type: str = "any",
              window: str = "Any time", sources: list[str] | None = None) -> list[tuple[int, Candidate]]:
    """(number, reference) pairs after the view filters and sort. Numbers come from relevance order, so the
    summary's [n] citations still point at the right item after re-sorting."""
    days = DATE_WINDOWS.get(window)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days) if days else None
    out = [(n, c) for n, c in enumerate(refs, 1)
           if (not sources or c["source"] in sources)
           and (source_type in (None, "any", "all") or c.get("source_type") == source_type)
           and (cutoff is None or parse_iso(c["published"]) >= cutoff)]
    if sort in ("date", "oldest"):
        out.sort(key=lambda p: p[1]["published"], reverse=sort == "date")
    elif sort == "upvotes":
        out.sort(key=lambda p: (p[1].get("upvotes", 0), -p[0]), reverse=True)
    return out


def _pct(rel: float) -> str:
    return "<1%" if rel < 0.005 else f"{round(rel * 100)}%"


def _score_badge(c: Candidate) -> str:
    """Match % = the cross-encoder's estimate that the item is relevant to the question."""
    rel = c.get("relevance")
    if c.get("weak"):
        label = f"Low match {_pct(rel)}" if rel is not None else "Low match"
        if c.get("rejected"):
            label += " · the model judged it off-topic"
        return f'<span class="nv-score low">{label}</span>'
    return f'<span class="nv-score">Match {_pct(rel)}</span>' if rel is not None else ""


REFS_EMPTY = ('<p class="nv-side-empty">The papers and posts behind each answer appear here, numbered as in the text. '
              'Click a number in an answer to find it here and on the map.</p>')


def _ref_item(n: int, c: Candidate, compact: bool = False) -> str:
    if compact:  # the summary waits behind a click; one open at a time
        label, text = ("Summary", c["digest"]) if c.get("digest") else ("Abstract", c.get("summary", ""))
        text = text[:600].rsplit(" ", 1)[0] + "…" if len(text) > 600 else text
        tag = _topic_tag(c["url"])
        body = (f'<details name="nv-ref"><summary>{label}</summary><p class="d">{html.escape(text)}</p>{tag}</details>'
                if text else tag)
        return (f'<li id="nv-ref-{n}"><span class="n">[{n}]</span><div><a class="t" href="{html.escape(c["url"])}" '
                f'target="_blank" rel="noopener">{html.escape(c["title"])}</a>'
                f'{_meta(c["source"], c.get("source_type", "paper"), c["published"], c.get("upvotes", 0))}'
                f'{_score_badge(c)}{body}</div></li>')
    if c.get("digest"):
        body = f'<p class="d"><span class="lbl">Model summary</span>{html.escape(c["digest"])}</p>'
    else:
        text = c.get("summary", "")
        text = text[:320].rsplit(" ", 1)[0] + "…" if len(text) > 320 else text
        body = f'<p class="d ab"><span class="lbl">From the abstract</span>{html.escape(text)}</p>' if text else ""
    return (f'<li id="nv-ref-{n}"><span class="n">[{n}]</span><div>'
            f'<a class="t" href="{html.escape(c["url"])}" target="_blank" rel="noopener">{html.escape(c["title"])}</a>'
            f'{_meta(c["source"], c.get("source_type", "paper"), c["published"], c.get("upvotes", 0), _score_badge(c) + _topic_tag(c["url"]))}'
            f'{body}</div></li>')


def references_html(refs: list[Candidate], sort: str = "relevance", source_type: str = "any",
                    window: str = "Any time", sources: list[str] | None = None, shown: int = REF_PAGE,
                    summarized: int = 0, compact: bool = False) -> str:
    if not refs:
        return ""
    view = view_refs(refs, sort, source_type, window, sources)
    order = dict(REF_SORTS)
    sort_name = next((k for k, v in order.items() if v == sort), "relevance").lower()
    head = f"{len(refs):,} reference{'s' if len(refs) != 1 else ''} · sorted by {sort_name}"
    if len(view) < len(refs):
        head += f" · {len(view):,} match your filters"
        hidden = summarized - sum(1 for n, _ in view if n <= summarized)
        if hidden > 0:
            head += f" ({hidden} cited in the summary {'is' if hidden == 1 else 'are'} hidden)"
    if len(view) > shown:
        head += f" · showing {shown:,}"
    if not compact and any(c.get("relevance") is not None for c in refs):
        head += " · match % is how relevant the reranker judges each one to your question"
    items = "".join(_ref_item(n, c, compact) for n, c in view[:shown])
    body = f"<ol>{items}</ol>" if items else '<p class="empty">No reference matches these filters.</p>'
    title = "" if compact else "<h2>References</h2>"  # the panel's tab already says it
    return f'<section class="nv-refs">{title}<p class="nv-count">{head}</p>{weak_warning(refs)}{body}</section>'


def weak_warning(refs: list[Candidate]) -> str:
    weak = sum(1 for c in refs if c.get("weak"))
    if not weak:
        return ""
    strong = len(refs) - weak
    if strong:
        text = (f"Only {strong} reference{' matched' if strong == 1 else 's matched'} your question well. "
                f"{weak} more with low match scores {'is' if weak == 1 else 'are'} shown so you have at least "
                f"{len(refs)}; treat {'it' if weak == 1 else 'them'} as leads, not answers.")
    else:
        text = (f"No reference matched your question well. These {weak} are the closest, with low match scores; "
                "treat them as leads, not answers. Try other words or a broader question.")
    return f'<p class="nv-warn" role="note">{text}</p>'


def has_more(refs: list[Candidate], shown: int, sort: str = "relevance", source_type: str = "any",
             window: str = "Any time", sources: list[str] | None = None) -> bool:
    return len(view_refs(refs, sort, source_type, window, sources)) > shown


# kept for callers that want markdown (e.g. MCP clients reading the API output)
def format_references(refs: list[Candidate]) -> str:
    return "\n\n".join(f"[{n}] [{c['title']}]({c['url']}) ({c['source']}, {human_date(c['published'])})"
                       + (f", match {_pct(c['relevance'])}" if c.get("relevance") is not None else "")
                       + (" (low match)" if c.get("weak") else "")
                       + (f"\n{c['digest']}" if c.get("digest") else "") for n, c in enumerate(refs, 1))


STEP_LABEL = {
    "retrieve": "Pulled from the collection",
    "rerank": "Relevant after reranking",
    "grade_documents": "Reviewed and kept by the model",
    "live_search": "Found by a live arXiv search",
    "generate": "In the results",
}
STEP_NOTE = {
    "input_guardrail": "Checking safety and privacy",
    "analyze_query": "Reading your question",
    "rewrite_query": "Too few were relevant, so the question was reworded and searched again",
    "output_guardrail": "Verifying citations and privacy",
}
STEPS_EMPTY = ("<div class='nv-steps-empty'>As the assistant works, this panel shows how the collection is "
               "narrowed, with the real count at each step:<ol>"
               "<li>Pull candidates by keyword (BM25) and meaning (embeddings).</li>"
               "<li>Rerank them with a cross-encoder; keep every one that is relevant.</li>"
               "<li>The model reviews the best ones and writes a short summary of each.</li>"
               "<li>If too few are relevant: reword the question, then search arXiv live.</li></ol></div>")

def _bar(count: int, was: int | None, total: int) -> str:
    scale = math.log10(max(total, 10) + 1)

    def pct(n: int) -> float:
        return min(100.0, round(100 * math.log10(n + 1) / scale, 1)) if n > 0 else 0.0

    was_el = f'<span class="was" style="width:{pct(was)}%"></span>' if was is not None and was > count else ""
    return f'<span class="nv-rail" aria-hidden="true">{was_el}<span class="kept" style="width:{pct(count)}%"></span></span>'


def _fmt_pii(findings: list[dict] | None) -> str:
    if not findings:
        return "None"
    return ", ".join(f"{f.get('entity_type', '?')}×{f.get('count', 1)}" for f in findings)


def guardrail_card_html(report: dict | None) -> str:
    """Compact inline Guardrails & PII verdict card shown in the right panel after a prompt finishes."""
    if not report:
        return ""
    allowed = bool(report.get("allowed", True))
    in_flags = list(report.get("input_flags") or [])
    out_flags = list(report.get("output_flags") or [])
    in_pii = list(report.get("input_pii") or [])
    out_pii = list(report.get("output_pii") or [])
    docs_san = int(report.get("docs_sanitized") or 0)
    valid_cites = list(report.get("valid_citations") or [])
    invalid_cites = list(report.get("invalid_citations") or [])
    bad_urls = list(report.get("hallucinated_urls") or [])
    cached = bool(report.get("cached"))

    if not allowed:
        pill_cls, pill_txt = "bad", "Blocked"
    elif in_flags or out_flags or in_pii or out_pii or docs_san:
        pill_cls, pill_txt = "warn", "Flagged"
    else:
        pill_cls, pill_txt = "ok", "Passed"
    if cached:
        pill_txt += " · cached"

    in_val = "Passed" if allowed else ("Blocked (" + ", ".join(in_flags or ["policy"]) + ")")
    if allowed and in_flags:
        in_val = ", ".join(in_flags)

    pii_parts = []
    if in_pii:
        pii_parts.append(f"in: {_fmt_pii(in_pii)}")
    if out_pii:
        pii_parts.append(f"out: {_fmt_pii(out_pii)}")
    pii_val = "; ".join(pii_parts) if pii_parts else "None detected"

    rows_ = [
        f'<li><span class="k">Input</span><span class="v">{html.escape(in_val)}</span></li>',
        f'<li><span class="k">PII</span><span class="v">{html.escape(pii_val)}</span></li>',
    ]
    if docs_san:
        rows_.append(f'<li><span class="k">Docs sanitized</span><span class="v">{docs_san}</span></li>')
    if allowed:
        tot_cites = len(valid_cites) + len(invalid_cites)
        out_parts = []
        if tot_cites:
            out_parts.append(f"{len(valid_cites)}/{tot_cites} cites valid")
        if invalid_cites:
            out_parts.append(f"{len(invalid_cites)} stripped")
        if bad_urls:
            out_parts.append(f"{len(bad_urls)} URLs removed")
        if not out_parts:
            out_parts.append(", ".join(out_flags) if out_flags else "Clean")
        rows_.append(f'<li><span class="k">Output</span><span class="v">{html.escape(" · ".join(out_parts))}</span></li>')

    checks = list(report.get("checks") or [])
    checks_html = ""
    if checks:
        items = []
        for c in checks:
            st = str(c.get("status") or "passed")
            cls = "bad" if st == "blocked" else ("warn" if st in ("redacted", "sanitized", "warned") else "ok")
            detail_txt = f" — {c['detail']}" if c.get("detail") and c["detail"] not in ("ok", "clean") else ""
            items.append(
                f'<li><span>{html.escape(str(c.get("name") or c.get("id") or ""))}{html.escape(detail_txt)}</span>'
                f'<span class="nv-guard-pill {cls}">{html.escape(st)}</span></li>'
            )
        checks_html = (
            f'<details class="nv-guard-checks"><summary>Rule checks ({len(checks)})</summary>'
            f'<ul>{"".join(items)}</ul></details>'
        )

    return (
        f'<div class="nv-guard" aria-label="Guardrails and PII check results">'
        f'<div class="nv-guard-head"><span class="nv-guard-title">Guardrails &amp; PII</span>'
        f'<span class="nv-guard-pill {pill_cls}">{html.escape(pill_txt)}</span></div>'
        f'<ul class="nv-guard-list">{"".join(rows_)}</ul>{checks_html}</div>'
    )


def guardrails_catalog_html() -> str:
    """Render all custom-defined guardrails grouped by Patronus AI pillar with descriptions."""
    catalog = get_guardrail_catalog()
    pillars = ("Technical", "Ethical", "Operational")
    sections = []
    for p in pillars:
        rules = [r for r in catalog if r.pillar == p]
        if not rules:
            continue
        lis = []
        for r in rules:
            lis.append(
                f'<li class="nv-rule-item"><div class="nv-rule-head">'
                f'<span class="nv-rule-name">{html.escape(r.name)}</span>'
                f'<span class="nv-rule-tag">{html.escape(r.stage)}</span>'
                f'<span class="nv-rule-tag">{html.escape(r.action)}</span>'
                f'</div><p class="nv-rule-desc">{html.escape(r.description)}</p></li>'
            )
        sections.append(f'<section class="nv-pillar"><h3>{p} ({len(rules)})</h3>'
                        f'<ul class="nv-rule-list">{"".join(lis)}</ul></section>')
    return (
        f'<details class="nv-catalog" open>'
        f'<summary>Custom Guardrails Catalog ({len(catalog)} active rules · Technical, Ethical &amp; Operational)</summary>'
        f'<div class="nv-catalog-grid">{"".join(sections)}</div></details>'
    )


def _utc(ts: int | None) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M") if ts else "—"


def users_html(people: list[dict], limit: int) -> str:
    """Everyone with a warning, with the prompts that earned them, so the owner can judge an unblock."""
    if not people:
        return '<div class="nv-traces nv-users"><p class="nv-hint">Nobody has a warning.</p></div>'
    trs = []
    for u in people:
        blocked = u["blocked_at"] is not None
        pill = '<span class="nv-guard-pill bad">Blocked</span>' if blocked \
            else '<span class="nv-guard-pill warn">Warned</span>'
        why = "".join(f'<li>{html.escape(_utc(w["ts"]))} · {html.escape(w["rule"])}: {html.escape(w["prompt"])}</li>'
                      for w in u["warnings"])
        trs.append(f'<tr><td>{html.escape(u["name"])}</td><td>{pill}</td><td>{len(u["warnings"])} of {limit}</td>'
                   f'<td>{html.escape(_utc(u["blocked_at"]))}</td><td class="prompt"><ul>{why}</ul></td></tr>')
    return ('<div class="nv-traces nv-users"><table><thead><tr><th>User</th><th>Status</th><th>Warnings</th>'
            f'<th>Blocked since (UTC)</th><th>What they sent</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div>')


def traces_html(entries: list[dict], log_path: str = "") -> str:
    """Render the per-prompt Guardrails & PII trace table for the Traces tab."""
    if not entries:
        where = f" (log: <code>{html.escape(log_path)}</code>)" if log_path else ""
        return (f'<div class="nv-traces"><p class="nv-hint">No prompts traced yet for this filter{where}. '
                f'Ask a question on the Ask tab or rewrite a draft on the Post tab to see guardrail and PII '
                f'check results recorded here.</p></div>')

    total = len(entries)
    n_blocked = sum(1 for e in entries if (e.get("guardrail_report") or {}).get("allowed") is False
                    or (e.get("output") or {}).get("guardrail_blocked")
                    or (e.get("output") or {}).get("blocked"))
    n_pii = sum(1 for e in entries if (e.get("guardrail_report") or {}).get("input_pii")
                or (e.get("guardrail_report") or {}).get("output_pii")
                or (e.get("scores", {}).get("pii_detected", [0])[0] > 0)
                or (e.get("scores", {}).get("polish_pii_detected", [0])[0] > 0))
    n_passed = total - n_blocked
    ep_labels = {"rag_assistant": "Ask", "rag_assistant_cached": "Ask (cached)", "polish_post": "Post rewrite"}

    trs = []
    for e in entries:
        rep = e.get("guardrail_report") or {}
        ts = str(e.get("timestamp") or "")[:19].replace("T", " ")
        ep = ep_labels.get(str(e.get("entrypoint") or ""), str(e.get("entrypoint") or "—"))
        prompt = str(e.get("prompt_redacted") or "")[:160]
        if len(str(e.get("prompt_redacted") or "")) > 160:
            prompt += "…"
        allowed = rep.get("allowed", not bool((e.get("output") or {}).get("guardrail_blocked") or (e.get("output") or {}).get("blocked")))
        in_flags = rep.get("input_flags") or []
        out_flags = rep.get("output_flags") or []
        in_pii = rep.get("input_pii") or []
        out_pii = rep.get("output_pii") or []
        docs_san = int(rep.get("docs_sanitized") or 0)

        if not allowed:
            in_badge = f'<span class="nv-guard-pill bad">Blocked</span>'
            if in_flags:
                in_badge += f'<div style="font-size:12px;color:var(--graphite);margin-top:2px">{html.escape(", ".join(in_flags))}</div>'
        elif in_flags:
            in_badge = f'<span class="nv-guard-pill warn">{html.escape(", ".join(in_flags))}</span>'
        else:
            in_badge = '<span class="nv-guard-pill ok">Passed</span>'

        pii_parts = []
        if in_pii:
            pii_parts.append(f"in: {_fmt_pii(in_pii)}")
        if out_pii:
            pii_parts.append(f"out: {_fmt_pii(out_pii)}")
        pii_cell = (f'<span class="nv-guard-pill warn">{html.escape("; ".join(pii_parts))}</span>'
                    if pii_parts else '<span style="color:var(--graphite)">None</span>')

        out_parts = []
        valid_c = rep.get("valid_citations") or []
        invalid_c = rep.get("invalid_citations") or []
        if valid_c or invalid_c:
            out_parts.append(f"{len(valid_c)}/{len(valid_c) + len(invalid_c)} cites")
        if docs_san:
            out_parts.append(f"{docs_san} doc sanitized")
        if out_flags:
            out_parts.append(", ".join(out_flags))
        out_cell = html.escape(" · ".join(out_parts)) if out_parts else ("—" if not allowed else "Clean")

        lat = e.get("latency_ms")
        lat_s = f"{float(lat):.0f} ms" if lat is not None else "—"
        detail_json = html.escape(json.dumps({
            "trace_id": e.get("trace_id"),
            "guardrail_report": rep,
            "scores": e.get("scores"),
            "spans": e.get("spans"),
            "error": e.get("error"),
        }, indent=2, ensure_ascii=False))
        inspect = f'<details><summary>Inspect</summary><pre>{detail_json}</pre></details>'
        trs.append(
            f'<tr><td style="white-space:nowrap;font-size:12px;color:var(--graphite)">{html.escape(ts)}</td>'
            f'<td style="white-space:nowrap">{html.escape(str(trace_user(e).get("name") or "—"))}</td>'
            f'<td style="white-space:nowrap">{html.escape(ep)}</td>'
            f'<td class="prompt">{html.escape(prompt) or "—"}</td>'
            f'<td>{in_badge}</td><td>{pii_cell}</td><td>{out_cell}</td>'
            f'<td class="num">{html.escape(lat_s)}</td><td>{inspect}</td></tr>'
        )

    summary = (
        f'<div class="nv-traces-stats">'
        f'<span><strong>{total:,}</strong> traced</span>'
        f'<span><strong>{n_passed:,}</strong> passed</span>'
        f'<span><strong>{n_blocked:,}</strong> blocked</span>'
        f'<span><strong>{n_pii:,}</strong> with PII</span>'
        f'</div>'
    )
    return (
        f'<div class="nv-traces">{summary}'
        f'<table><thead><tr><th>UTC time</th><th>User</th><th>Source</th><th>Prompt (PII-redacted)</th>'
        f'<th>Input check</th><th>PII</th><th>Output check</th><th style="text-align:right">Latency</th>'
        f'<th>Details</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div>'
    )


def sieve_html(total: int, steps: list[dict], trace: list[str] | None = None, working: bool = False,
               guardrail_report: dict | None = None) -> str:
    """The narrowing from the whole collection to the items used in the answer, one row per step."""
    if not steps and not working:
        return STEPS_EMPTY
    out = [f'<div class="nv-step"><span class="label">In the collection</span>{_bar(total, None, total)}'
           f'<span class="count">{total:,}</span></div>']
    pool = total
    for i, st in enumerate(steps):
        new = " new" if i == len(steps) - 1 else ""
        node, count = st["node"], st.get("count")
        if node in STEP_NOTE:
            if node in ("input_guardrail", "analyze_query", "output_guardrail") and i != len(steps) - 1:
                continue  # only show transient check/reading steps while they are the current step
            out.append(f'<div class="nv-step note{new}"><span class="label">{STEP_NOTE[node]}</span></div>')
            continue
        if node == "live_search":
            out.append(f'<div class="nv-step{new}"><span class="label">{STEP_LABEL[node]}</span>'
                       f'{_bar(count, None, total)}<span class="count">+{count}</span></div>')
            pool = count
            continue
        # outline = what this step filtered out; only retrieve (from the collection) and rerank (from the pool) narrow
        was = {"retrieve": total, "rerank": pool}.get(node)
        label = STEP_LABEL.get(node, node)
        if node == "generate" and st.get("summarized"):
            label += f" (summary from the best {st['summarized']})"
        out.append(f'<div class="nv-step{new}"><span class="label">{label}</span>'
                   f'{_bar(count or 0, was, total)}<span class="count">{count or 0:,}</span></div>')
        if node == "retrieve":
            pool = count or 0
    legend = ('<p class="nv-legend"><i class="k"></i>kept<i class="d"></i>filtered out at this step</p>'
              if len(steps) > 1 else "")
    detail = ""
    if trace:
        lines = "".join(f"<li>{re.sub(r'[*_]{1,2}([^*_]+)[*_]{1,2}', r'<strong>\1</strong>', html.escape(t))}</li>"
                        for t in trace)
        detail = f"<details><summary>Technical details</summary><ol>{lines}</ol></details>"
    card = guardrail_card_html(guardrail_report)
    return f'<section class="nv-sieve" aria-label="How the collection was narrowed">{"".join(out)}{legend}{card}{detail}</section>'


def answer_md(question: str, body: str, note: str = "") -> str:
    """One answer as a page of its own, for the API (the chat shows messages instead)."""
    note = f"<p class='nv-note'>{html.escape(note)}</p>\n\n" if note else ""
    return f"<div class='nv-prose'>\n\n### {html.escape(question)}\n\n{note}{body}\n\n</div>"


N_SCREEN = 12  # how many outputs chat_screen fills


def chat_screen(session: dict, limits: Limits, locate: Callable, pending: str | None = None, reply: str = "",
                sieve: str | None = None, box: str | None = None, active: int | None = None) -> tuple:
    """Everything the chat page shows for a session, in the order of build_ui's `screen` outputs.

    While a question runs (`pending` without `box`) the input is locked and the references and the map stay on the
    previous answer. `box` is the text to leave in the input: "" after an answer, the question after a failure."""
    running = pending is not None and box is None
    use = usage(session, limits)
    turn = active or last_answered(session)
    return (messages(session, pending, reply),
            sieve if sieve is not None else gr.skip(),
            gr.update(value="" if running else (box or ""), interactive=not running),
            session,
            gr.skip() if running else results_of(session, turn),
            meter_html(use),
            gr.update(visible=use.level != "full"),
            gr.update(visible=use.level == "full"),
            full_html(can_continue(session)),
            gr.update(visible=can_continue(session)),
            gr.skip() if running else gr.update(selected="refs"),  # a new answer brings its references forward
            gr.skip() if running else focus_html(focus_payload(session, locate, active)))


# ---------------------------------------------------------------- layout
# ---------------------------------------------------------------- the Post tab: a weekly LinkedIn roundup
POST_INTRO = ("Pick a topic to get a LinkedIn post about its papers and blog posts from the last 7 days. "
              "Tick or untick items to change the post, edit the text if you like, then copy it. Only you, the owner "
              "of this app, can see this tab.")


def pick_label(it: NewsItem) -> str:
    """One line per item in the pick list: kind, title, then where and when."""
    kind = "●" if it.source_type == "paper" else "◆"
    up = f", {it.upvotes} upvote{'s' if it.upvotes != 1 else ''}" if it.upvotes else ""
    return f"{kind} {it.title} ({it.source}, {human_date(it.published)}{up})"


def picks_head(n: int, topic: str) -> str:
    if not topic:
        return '<p class="nv-post-head">Type a topic and press Enter.</p>'
    if not n:
        return (f'<p class="nv-post-head">Nothing on {html.escape(topic)} from the last {WEEK_DAYS} days. '
                f'Try a broader topic, or add items with the search below.</p>')
    return (f'<p class="nv-post-head">The {n} closest matches from the last {WEEK_DAYS} days, best first. '
            f'The top {min(n, DEFAULT_PICKS)} are in the post.</p>')


def _trim_url(url: str) -> str:
    """The link without the punctuation that follows it in a sentence. A closing bracket stays if the link opened it."""
    while url and (url[-1] in ".,;:!?'\"*>]" or (url[-1] == ")" and url.count(")") > url.count("("))):
        url = url[:-1]
    return url


def post_html(text: str) -> str:
    """The post as its readers will see it, with every link bold and clickable."""
    text, out, end = text or "", [], 0
    for m in URL_RE.finditer(text):
        url = html.escape(_trim_url(m.group()))
        out += [html.escape(text[end:m.start()]),
                f'<a href="{url}" target="_blank" rel="noopener"><strong>{url}</strong></a>']
        end = m.start() + len(_trim_url(m.group()))
    return f'<div class="nv-post-view">{"".join(out)}{html.escape(text[end:])}</div>'


def post_note_html(note: str) -> str:
    """What the last action did, or nothing."""
    return f'<p class="nv-post-note">{html.escape(note)}</p>' if note else ""


def post_meta_html(text: str) -> str:
    """Length against LinkedIn's limit and what shows before "see more"."""
    n = len(text or "")
    over = n > LINKEDIN_LIMIT
    count = (f'<span class="{"over" if over else ""}">{n:,} of {LINKEDIN_LIMIT:,} characters'
             f'{" — shorten it before posting" if over else ""}.</span>')
    fold = (f' Readers see this before "see more": <q>{html.escape(fold_preview(text))}</q>' if text else "")
    return f'<div class="nv-post-meta"><p>{count}{fold}</p></div>'


def build_ui(store: CorpusStore, source_names: list[str], assistant_fn: Callable,
             refresh_fn: Callable[[], str], pull_mode: bool = False,
             polish_fn: Callable[[str], tuple[str, str]] | None = None,
             chat_fn: Callable | None = None, limits: Limits = Limits(),
             locate: Callable[[list[dict]], list[dict | None]] = lambda refs: [None] * len(refs),
             accounts: Accounts | None = None, account_fn: Callable | None = None) -> gr.Blocks:
    """`assistant_fn` answers one question for the API and MCP tool; `chat_fn(message, session)` runs the chat page
    and yields chat_screen(...) tuples; `locate` places references on the map. `refresh_fn` collects new papers,
    which only an admin of `accounts` may start; the Post and Sources tabs are for that admin too."""

    def search(query: str, sources: list[str] | None = None, source_type: str = "any", window: str = ANY_TIME,
               sort: str = "relevance") -> str:
        """Keyword (BM25) search over collected AI papers and posts. Quote a phrase to require it verbatim.

        Args:
            query: keywords, e.g. 'mixture of experts "load balancing"'
            sources: restrict to these sources (empty = all)
            source_type: "any", "paper" or "blog"
            window: one of "Any time", "Last 24 hours", "Last 3 days", "Last week", "Last month", "Last 3 months"
            sort: "relevance", "date" or "upvotes"
        """
        return search_page(query or "", sources, source_type, window, sort, SEARCH_PAGE)[0]

    def search_page(query: str, sources: list[str], source_type: str, window: str, sort: str,
                    shown: int, day: str | None = None) -> tuple[str, int]:
        """The first `shown` matches as rows, and how many there are; `day` (YYYY-MM-DD) keeps one UTC day."""
        hits = [it for it, _ in keyword_search(store, query, sources or None, source_type,
                                               DATE_WINDOWS.get(window), sort)
                if day is None or str(utc_day(it)) == day]
        n = len(hits)
        line = f"{n:,} result{'s' if n != 1 else ''}" + (f", showing the first {shown:,}" if n > shown else "")
        return rows(hits[:shown], query, line), n

    def browse(query: str, sources: list[str], source_type: str, published: str, sort: str,
               shown: int = SEARCH_PAGE):
        """The Browse tab's one list: the last days by date until there are keywords, a date or a sort order.
        `published` is a window from DATE_WINDOWS or one day as YYYY-MM-DD."""
        query, published = (query or "").strip(), published or ANY_TIME
        day = None if published in DATE_WINDOWS else published
        if query or (day is None and (published != ANY_TIME or sort != "relevance")):
            out, n = search_page(query, sources, source_type, published, sort, shown, day)
        elif day is None:
            out, n = latest_html(latest_groups(sources, source_type), PER_DAY), 0
        else:
            out, n = latest_page(sources, source_type, day, PER_DAY, shown, sort)
        return out, shown, gr.update(visible=n > shown)

    def browse_more(query, sources, source_type, published, sort, shown):
        return browse(query, sources, source_type, published, sort, int(shown or 0) + SEARCH_PAGE)

    def browse_cleared(query, sources, source_type, published, sort):
        """Runs while typing, but only acts once the box is empty: the days come back without pressing Enter."""
        return [gr.skip()] * 3 if (query or "").strip() else browse(query, sources, source_type, published, sort)

    def refine(results: dict, sort: str, source_type: str, window: str, sources: list[str], shown: int = REF_PAGE):
        refs = (results or {}).get("refs", [])
        if not refs:
            return REFS_EMPTY, shown, gr.update(visible=False), gr.update(visible=False)
        asked = f'<p class="nv-refs-for">For <q>{html.escape(results["q"])}</q></p>' if results.get("q") else ""
        listed = references_html(refs, sort, source_type, window, sources, shown, results.get("summarized", 0), compact=True)
        return (f'<div class="nv-refs-list" data-nv-turn="{int(results.get("turn") or 0)}">{asked}{listed}</div>', shown,
                gr.update(visible=has_more(refs, shown, sort, source_type, window, sources)), gr.update(visible=True))

    def render_history(hist: list, tz: int, active: str | None = None) -> str:
        return history_html(hist, tz_offset_min=int(tz or 0), active=active)

    def save_history(session: dict, hist: list, tz: int):
        """After an answer: keep the chat with a compact copy of its references."""
        session = as_session(session)
        if not last_answered(session):
            return hist, render_history(hist, tz)  # nothing worth keeping yet
        hist = add_entry(hist, make_entry(session))
        return hist, render_history(hist, tz, session["id"])

    def restore_history(evt: gr.EventData, session: dict, hist: list, tz: int):
        """A saved chat was clicked: bring it back without running the model. It goes on if it has room."""
        entry = find(hist, str(getattr(evt, "entry", "") or (evt._data or {}).get("entry", "")))
        if entry is None:
            return (*[gr.skip()] * N_SCREEN, render_history(hist, tz))
        return (*chat_screen(restore(entry), limits, locate, sieve=SAVED_STEPS), render_history(hist, tz, entry["id"]))

    def offer_example(previous: int | None):
        """One example inside the empty chat, a different one each time; the pop-up has them all."""
        i = pick_example(previous)
        return gr.update(examples=[{"text": EXAMPLES[i]}]), i

    def example_question(evt: gr.EventData) -> str:
        return example_at((evt._data or {}).get("example"))

    def start_chat(session: dict, hist: list, tz: int, previous: int | None, keep: bool):
        """A new chat: blank, or starting from the last question and its main papers."""
        fresh = new_session(carry_over(as_session(session)) if keep else None)
        shown, *rest = chat_screen(fresh, limits, locate, sieve=STEPS_EMPTY)
        example, offered = offer_example(previous)
        return ({**example, "value": shown}, *rest, render_history(hist, tz), offered)

    def show_turn(evt: gr.SelectData, session: dict):
        """An answer in the chat was clicked: show its references, in the list and on the map."""
        session = as_session(session)
        index = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        turn = turn_of_message(session, int(index or 0))
        if not results_of(session, turn).get("refs"):
            return gr.skip(), gr.skip()
        return results_of(session, turn), focus_html(focus_payload(session, locate, turn))

    def refine_more(results, sort, source_type, window, sources, shown):
        return refine(results, sort, source_type, window, sources, int(shown or 0) + REF_PAGE)

    def latest_groups(sources, source_type):
        # one extra day: keyword_search's window is rolling, day_groups cuts at calendar days
        hits = keyword_search(store, "", sources or None, source_type, LATEST_DAYS + 1, "date")
        return day_groups([h[0] for h in hits])

    def latest(sources: list[str] | None = None, source_type: str = "any", day: str = ALL_DAYS,
               per_day: float = PER_DAY) -> str:
        """Papers and posts from the last 10 days, grouped by publication date (UTC), most upvoted first.

        Args:
            sources: source names to keep; empty means all
            source_type: "any", "paper" or "blog"
            day: "all" for every day (top `per_day` each), or one date as YYYY-MM-DD for that whole day
            per_day: how many items to show under each date when day is "all" (5 to 50)
        """
        return latest_page(sources, source_type, day, per_day, DAY_PAGE)[0]

    def latest_page(sources, source_type, day, per_day, shown, sort="relevance") -> tuple[str, int]:
        groups = latest_groups(sources, source_type)
        if not day or day == ALL_DAYS:
            return latest_html(groups, min(50, max(5, int(per_day)))), 0
        d, items = next(((d, g) for d, g in groups if d.isoformat() == day), (None, []))
        if sort == "date":  # otherwise as day_groups left them: most upvoted first
            items = sorted(items, key=lambda it: it.published, reverse=True)
        return latest_day_html(d, items, int(shown)), len(items)

    def published_choices():
        """The date windows, then each of the last days that has items."""
        days = [(f'{d.strftime("%a %-d %b")} ({len(g):,})', d.isoformat()) for d, g in latest_groups(None, "any")]
        return gr.update(choices=[(w, w) for w in DATE_WINDOWS] + days, value=ANY_TIME)

    def pick_day(evt: gr.EventData, current: str):
        """A day's bar was clicked: list that day, or every day again if it was the one shown."""
        day = str((evt._data or {}).get("day"))
        if day not in {d.isoformat() for d, _ in latest_groups(None, "any")}:
            return gr.skip()
        return ANY_TIME if day == current else day

    def is_owner(profile: gr.OAuthProfile | None) -> bool:
        return accounts is not None and accounts.is_admin(profile)

    def show_owner_tabs(profile: gr.OAuthProfile | None = None):
        """Shows the Post and Sources tabs to an admin. Only a convenience: a request can call their handlers without
        the page, so each of them checks again."""
        return [gr.update(visible=is_owner(profile))] * 2

    def status(profile: gr.OAuthProfile | None = None) -> str:
        """Collection size, last update time and the health of each source. Admins only."""
        if not is_owner(profile):
            return ""
        s = store.stats()
        names = sorted(set(s["by_source"]) | set(s["source_status"]), key=lambda k: -s["by_source"].get(k, 0))
        trs = []
        for name in names:
            st = s["source_status"].get(name, "")
            ok = st.startswith("ok")
            note = "working" if ok else (html.escape(st.removeprefix("error: "))[:120] or "not fetched yet")
            trs.append(f'<tr><td><span class="nv-dot {"ok" if ok else "bad"}"></span>{html.escape(name)}</td>'
                       f'<td class="n">{s["by_source"].get(name, 0):,}</td><td>{note}</td></tr>')
        where = ("New items are collected weekly by a GitHub Action and saved to a Hugging Face "
                 "dataset; this app downloads the latest copy automatically." if pull_mode else
                 "This app collects new items on a weekly schedule.")
        return (f'<div class="nv-sources"><p class="nv-hint">{s["total"]:,} items, updated {ago(s["last_refresh"])}. '
                f'{where}</p><table><thead><tr><th>Source</th><th style="text-align:right">Items</th>'
                f'<th>Last update</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div>')

    def refresh_now(profile: gr.OAuthProfile | None = None) -> tuple[str, str, str]:
        """Collect new papers and posts from every source now. Admins only; takes minutes."""
        if not is_owner(profile):
            raise gr.Error("Only an admin of this app can collect new papers. Sign in with an admin account first.")
        msg = refresh_fn()
        return f'<p class="nv-hint">{html.escape(msg)}</p>', status(profile), masthead_html(store)

    def map_data(*_) -> dict:  # Gradio passes the JS call's arguments; this takes none
        """The research map (topics, papers, links); fetched by the map's own script, not part of the API."""
        return research_map(store, max_age_days=app_settings.map_refresh_days)

    def landing() -> tuple[str, str]:
        # the same days as the list, so every bar leads to one
        return (stats_html(collection_stats(store, days=LATEST_DAYS)),
                map_payload_html(research_map(store, max_age_days=app_settings.map_refresh_days)))

    global _topic_lookup
    _topic_lookup = lambda url: topic_of(store).get(url)  # noqa: E731

    def _picked(ids: list[str]) -> list[NewsItem]:
        with store._lock:
            return [store.items[i] for i in ids if i in store.items]

    def _post_for(topic: str, custom: str, picked_ids: list[str], shown: list[str]) -> str:
        name, spec = topic_spec(topic, custom)
        order = {i: n for n, i in enumerate(shown)}  # the post follows the list's order, not click order
        ids = sorted((i for i in picked_ids or [] if i in order), key=order.get)
        return draft_post(name, _picked(ids), spec["tags"], category_count(store, spec["categories"]))

    def post_topic(topic: str, custom: str, profile: gr.OAuthProfile | None = None):
        """A topic was picked: list the week's best matches, tick the top few and draft the post."""
        if not is_owner(profile):
            return [gr.skip()] * 7
        name, spec = topic_spec(topic, custom)
        matches = [it for it, _ in topic_matches(store, spec["query"], spec["categories"])] if name else []
        shown = [it.id for it in matches]
        picked = shown[:DEFAULT_PICKS]
        text = _post_for(topic, custom, picked, shown)
        return (picks_head(len(shown), name), gr.update(choices=[(pick_label(it), it.id) for it in matches],
                                                        value=picked),
                shown, text, post_html(text), post_meta_html(text), "")

    def post_rebuild(topic: str, custom: str, picked_ids: list[str], shown: list[str],
                     profile: gr.OAuthProfile | None = None):
        if not is_owner(profile):
            return [gr.skip()] * 4
        text = _post_for(topic, custom, picked_ids, shown)
        return text, post_html(text), post_meta_html(text), ""

    def post_find(query: str, picked_ids: list[str], shown: list[str], profile: gr.OAuthProfile | None = None):
        """Add this week's keyword matches to the end of the list, unticked."""
        if not is_owner(profile):
            return [gr.skip()] * 4
        found = [it for it, _ in keyword_search(store, query, days=WEEK_DAYS, limit=10)] if query.strip() else []
        new = [it.id for it in found if it.id not in shown]
        shown = shown + new
        note = (f"Added {len(new)} from this week to the end of the list; tick them to use them." if new else
                "Nothing new from this week matches that." if query.strip() else "")
        return (gr.update(choices=[(pick_label(it), it.id) for it in _picked(shown)], value=picked_ids or []),
                shown, "" if new else query, post_note_html(note))

    def post_polish(text: str, profile: gr.OAuthProfile | None = None, request: gr.Request | None = None):
        if not is_owner(profile):
            return [gr.skip()] * 4
        if polish_fn is None:
            out, note = text, "Rewriting needs the AI model, which is not loaded here."
        else:
            out, note = polish_fn(text, profile, request)
        return (out, post_html(out), post_meta_html(out),
                post_note_html(note or "Rewritten with AI. Check it before posting."))

    login = accounts is not None and accounts.login_required

    def show_account(profile: gr.OAuthProfile | None = None, request: gr.Request | None = None):
        """The gate above the input, whether the input is there, and whether the traces are."""
        if account_fn is None:
            return "", gr.update(visible=True), gr.update(visible=False), gr.update(visible=True)
        me = account_fn(profile, request)
        closed = not me["signed_in"] or me["standing"].blocked
        return (gate_html(me["signed_in"], me["standing"]), gr.update(visible=not closed),
                gr.update(visible=me["admin"]), gr.update(visible=not me["admin"]))

    with gr.Blocks(title="AI Research Navigator") as demo:
        masthead = gr.HTML(masthead_html(store))
        if login:
            gr.LoginButton("Sign in with Hugging Face", logout_value="Sign out ({})", size="sm", elem_classes="nv-login")
        with gr.Tabs():
            with gr.Tab("Ask"):
                # the map over the chat and its references. CSS (.nv-band, .nv-work) sets the heights, so nothing that
                # loads or grows inside moves the page.
                with gr.Column(elem_classes="nv-ask-page"):
                    with gr.Column(elem_classes="nv-band", min_width=0):
                        # the map stays mounted for the whole visit; the chat only changes what it lights
                        gr.HTML(MAP_HTML, head=MAP_HEAD, js_on_load=MAP_JS, server_functions=[map_data],
                                elem_classes="nv-flush")
                        map_payload = gr.HTML("", elem_classes="nv-flush nv-data")  # filled privately by demo.load
                        focus = gr.HTML("", elem_classes=["nv-flush", "nv-data", "nv-focus"])  # what the map lights
                    with gr.Row(elem_classes="nv-work"):
                        with gr.Column(scale=3, min_width=0, elem_classes="nv-chat"):
                            with gr.Row(elem_classes="nv-chat-head"):
                                meter = gr.HTML(meter_html(usage(new_session(), limits)), elem_classes="nv-flush")
                                popup = gr.HTML(examples_html(), js_on_load=EXAMPLES_JS,
                                                elem_classes=["nv-flush", "nv-ex-box"])
                                new_chat = gr.Button("New chat", size="sm", variant="secondary")
                            chat = gr.Chatbot(show_label=False, elem_classes="nv-log", placeholder=ASK_EMPTY,
                                              examples=[],  # offer_example adds one; a default would change under the cursor
                                              buttons=["copy"],
                                              layout="bubble", group_consecutive_messages=False)
                            gate = gr.HTML(elem_classes=["nv-flush", "nv-gate-box"])
                            # around everything chat_screen shows and hides, so a new or reopened chat can't bring the
                            # input back; the block itself is enforced in chat_fn
                            with gr.Column(elem_classes="nv-door", visible=not login) as door:
                                with gr.Column(elem_classes="nv-composer") as composer:
                                    msg = gr.Textbox(placeholder=ASK_PLACEHOLDER, show_label=False, lines=1, max_lines=4,
                                                     max_length=app_settings.guardrails_max_query_chars, submit_btn="Ask",
                                                     elem_classes="nv-ask")
                                with gr.Column(elem_classes="nv-full-box", visible=False) as full_box:
                                    full_note = gr.HTML(elem_classes="nv-flush")
                                    with gr.Row():
                                        go_on = gr.Button("Continue in a new chat", variant="primary", size="md")
                                        fresh = gr.Button("Start fresh", variant="secondary", size="md")
                        with gr.Column(scale=1, min_width=0, elem_classes="nv-side"):
                            with gr.Tabs(selected="refs") as side:
                                with gr.Tab("References", id="refs"):
                                    with gr.Accordion("Sort and filter", open=False, visible=False,
                                                      elem_classes="nv-ref-tools") as tools:
                                        a_sort = gr.Dropdown(REF_SORTS, value="relevance", label="Sort by")
                                        a_type = gr.Radio(TYPE_CHOICES, value="any", label="Type")
                                        a_window = gr.Dropdown(list(DATE_WINDOWS), value="Any time", label="Published")
                                        a_sources = gr.Dropdown(source_names, multiselect=True, label="Sources",
                                                                info="Empty means all")
                                    refs = gr.HTML(REFS_EMPTY, elem_classes="nv-flush")
                                    more = gr.Button("Show more", size="sm", variant="secondary", visible=False,
                                                     elem_classes="nv-more")
                                with gr.Tab("Steps", id="steps"):
                                    sieve = gr.HTML(STEPS_EMPTY, elem_classes="nv-flush")
                                with gr.Tab("History", id="history"):
                                    hist_view = gr.HTML(history_html([]), js_on_load=HIST_JS, elem_classes="nv-flush")
                                    hist_clear = gr.Button("Clear all", size="sm", variant="secondary",
                                                           elem_classes="nv-hist-clear")
                # gr.State is hidden from the API/MCP schema and stays on the server, so a visitor cannot send a
                # session that skips the limit
                session = gr.State(None)  # as_session starts one
                results = gr.State({})
                shown = gr.State(REF_PAGE)
                # past chats live in the visitor's browser (localStorage), never on the server. A fixed key: Gradio's
                # default is random per start, which would wipe every visitor's history whenever the Space restarts.
                hist = gr.BrowserState([], storage_key="nv-ask-history", secret=HISTORY_SECRET)
                # which example the empty chat offered last, so the next page or chat offers another
                offered = gr.BrowserState(None, storage_key="nv-example", secret=HISTORY_SECRET)
                tz = gr.State(0)  # the browser's getTimezoneOffset(), to group by the visitor's own days
                screen = [chat, sieve, msg, session, results, meter, composer, full_box, full_note, go_on, side,
                          focus]
                assert len(screen) == N_SCREEN
                view = [results, a_sort, a_type, a_window, a_sources]
                list_out = [refs, shown, more, tools]
                private = {"api_visibility": "private"}

                def example_text(evt: gr.SelectData) -> str:
                    return evt.value["text"] if isinstance(evt.value, dict) else str(evt.value)

                asked = msg.submit(chat_fn or assistant_fn, [msg, session], screen, trigger_mode="once", **private)
                picked = chat.example_select(example_text, None, msg, **private).then(
                    chat_fn or assistant_fn, [msg, session], screen, **private)
                popped = popup.click(example_question, None, msg, trigger_mode="once", **private).then(
                    chat_fn or assistant_fn, [msg, session], screen, **private)
                runs = [asked, picked, popped]
                for run in runs:
                    run.then(refine, view, list_out, **private).then(
                        save_history, [session, hist, tz], [hist, hist_view], **private).then(
                        None, js=FOCUS_BOX_JS, **private)
                chat.select(show_turn, session, [results, focus], **private).then(refine, view, list_out, **private)
                hist_view.click(restore_history, [session, hist, tz], screen + [hist_view], cancels=runs,
                                **private).then(refine, view, list_out, **private)
                hist_clear.click(None, [hist], [hist], js=HIST_CLEAR_JS, **private).then(
                    render_history, [hist, tz], hist_view, **private)
                for button, keep in ((new_chat, False), (fresh, False), (go_on, True)):
                    button.click(partial(start_chat, keep=keep), [session, hist, tz, offered],
                                 screen + [hist_view, offered],
                                 cancels=runs, **private).then(
                        refine, view, list_out, **private).then(None, js=FOCUS_BOX_JS, **private)
                for comp in (a_sort, a_type, a_window, a_sources):
                    comp.change(refine, view, list_out, **private)
                more.click(refine_more, view + [shown], list_out, **private)
                gr.api(assistant_fn, api_name="research_assistant")

            with gr.Tab("Browse"):
                stats = gr.HTML(js_on_load=STATS_JS)
                q = gr.Textbox(placeholder='Keywords, e.g. diffusion "video editing"', show_label=False,
                               submit_btn="Search", elem_classes="nv-ask")
                with gr.Row(elem_classes="nv-filters"):
                    b_sources = gr.Dropdown(source_names, multiselect=True, label="Sources", info="Empty means all")
                    b_type = gr.Radio(TYPE_CHOICES, value="any", label="Type")
                    b_published = gr.Dropdown(list(DATE_WINDOWS), value=ANY_TIME, label="Published",
                                              info=f"A period, or one of the last {LATEST_DAYS} days")
                    b_sort = gr.Radio([("Best match", "relevance"), ("Newest", "date"), ("Most upvoted", "upvotes")],
                                      value="relevance", label="Sort by")
                b_list = gr.HTML()
                b_more = gr.Button("Show more", size="sm", variant="secondary", visible=False, elem_classes="nv-more")
                b_shown = gr.State(SEARCH_PAGE)
                b_inputs = [q, b_sources, b_type, b_published, b_sort]
                b_out = [b_list, b_shown, b_more]
                q.submit(browse, b_inputs, b_out, api_visibility="private")
                # change, not input: Gradio's textbox sends input on key presses only, so never for Backspace or Cut
                q.change(browse_cleared, b_inputs, b_out, trigger_mode="always_last", show_progress="hidden",
                         api_visibility="private")
                for comp in (b_sources, b_type, b_published, b_sort):
                    comp.change(browse, b_inputs, b_out, api_visibility="private")
                stats.click(pick_day, b_published, b_published, show_progress="hidden", api_visibility="private")
                b_published.change(None, b_published, None, js=MARK_DAY_JS, api_visibility="private")
                b_more.click(browse_more, b_inputs + [b_shown], b_out, api_visibility="private")
                gr.api(search, api_name="search")
                gr.api(latest, api_name="latest_feed")

            with gr.Tab("Post", visible=False) as post_tab:  # show_owner_tabs opens it
                gr.HTML(f'<p class="nv-hint">{POST_INTRO}</p>', elem_classes="nv-flush")
                with gr.Row(elem_classes="nv-post-topics", equal_height=False):
                    p_topic = gr.Radio(list(TOPICS) + [OTHER], value=next(iter(TOPICS)), label="Topic", scale=4)
                    p_custom = gr.Textbox(label="Your topic", placeholder="e.g. protein design, then press Enter",
                                          visible=False, scale=1, min_width=240)
                with gr.Row(elem_classes="nv-desk nv-post", equal_height=False):
                    with gr.Column(scale=1, min_width=320, elem_classes="nv-post-list"):
                        p_head = gr.HTML(elem_classes="nv-flush")
                        p_find = gr.Textbox(label="Add more from this week",
                                            placeholder="Keywords, e.g. gaussian splatting", submit_btn="Find")
                        p_found = gr.HTML(elem_classes="nv-flush")
                        p_picks = gr.CheckboxGroup([], value=[], show_label=False, elem_classes="nv-picks")
                    with gr.Column(scale=1, min_width=320, elem_classes="nv-post-out"):
                        with gr.Tabs():
                            with gr.Tab("Preview"):
                                p_view = gr.HTML(post_html(""), elem_classes="nv-flush")
                            with gr.Tab("Edit"):
                                p_text = gr.Textbox(label="Your post", lines=20, max_lines=48, buttons=["copy"],
                                                    elem_classes="nv-post-text")
                        p_meta = gr.HTML(post_meta_html(""), elem_classes="nv-flush")
                        p_note = gr.HTML(elem_classes="nv-flush")
                        with gr.Row(elem_classes="nv-post-actions"):
                            p_copy = gr.Button("Copy post", variant="secondary", size="sm")
                            p_polish = gr.Button("Rewrite with AI", variant="secondary", size="sm",
                                                 visible=polish_fn is not None)
                            p_rebuild = gr.Button("Rebuild from the list", variant="secondary", size="sm")
                        gr.HTML('<p class="nv-post-note">Ticking or unticking items rebuilds the post, so make '
                                'text edits last.</p>', elem_classes="nv-flush")
                p_shown = gr.State([])
                topic_in = [p_topic, p_custom]
                # every handler that sets the text sets the preview as well: the textbox is not on the page while its tab
                # is closed, so its change event cannot be relied on
                post_out = [p_text, p_view, p_meta, p_note]
                topic_out = [p_head, p_picks, p_shown, *post_out]
                p_topic.change(lambda t: gr.update(visible=t == OTHER), p_topic, p_custom, api_visibility="private")
                p_topic.change(post_topic, topic_in, topic_out, api_visibility="private")
                p_custom.submit(post_topic, topic_in, topic_out, api_visibility="private")
                p_picks.input(post_rebuild, topic_in + [p_picks, p_shown], post_out,
                              api_visibility="private")
                p_rebuild.click(post_rebuild, topic_in + [p_picks, p_shown], post_out,
                                api_visibility="private")
                p_find.submit(post_find, [p_find, p_picks, p_shown], [p_picks, p_shown, p_find, p_found],
                              api_visibility="private")
                # change, not input: Gradio's textbox sends input on key presses only, so never for Backspace or Cut
                p_text.change(lambda t: (post_html(t), post_meta_html(t)), p_text, [p_view, p_meta],
                              trigger_mode="always_last", show_progress="hidden", api_visibility="private")
                p_polish.click(post_polish, p_text, post_out, api_visibility="private")
                p_copy.click(None, p_text, p_copy, js=COPY_POST_JS, api_visibility="private").then(
                    None, None, p_copy, js=COPY_RESET_JS, api_visibility="private")

            with gr.Tab("Traces") as traces_tab:
                gr.HTML(guardrails_catalog_html(), elem_classes="nv-flush")
                with gr.Column() as t_closed:
                    gr.HTML('<p class="nv-hint">The recorded prompts are visible to the owner of this app only.</p>',
                            elem_classes="nv-flush")
                with gr.Column(visible=False) as t_open:
                    t_people = gr.HTML(elem_classes="nv-flush")
                    with gr.Row(elem_classes="nv-filters"):
                        t_filter = gr.Radio(
                            [("All prompts", "all"), ("Flagged / blocked", "flagged"),
                             ("PII detected", "pii"), ("Post rewrites", "polish")],
                            value="all", label="Show",
                        )
                        t_user = gr.Dropdown([("Everyone", "")], value="", label="User")
                        t_unblock = gr.Button("Clear warnings and unblock", size="sm", variant="secondary", visible=False)
                        t_refresh = gr.Button("Refresh", size="sm", variant="secondary")
                    t_view = gr.HTML(elem_classes="nv-flush")

                def traces_view(filter_mode: str = "all", user_id: str = "", profile: gr.OAuthProfile | None = None):
                    # hiding the column is not enough: a request can call this without the page
                    if accounts is None or not accounts.is_admin(profile):
                        return "", "", gr.update(choices=[("Everyone", "")], value=""), gr.update(visible=False)
                    path = app_settings.trace_log_path
                    people = accounts.book.people()
                    seen = {u["id"]: u["name"] for u in map(trace_user, read_recent_traces(
                        path, limit=app_settings.trace_max_entries)) if u.get("id")}
                    seen.update({u["id"]: u["name"] for u in people})
                    user_id = user_id if user_id in seen else ""
                    entries = read_recent_traces(path, limit=app_settings.trace_max_entries, filter_mode=filter_mode,
                                                 user_id=user_id or None)
                    choices = [("Everyone", "")] + sorted(((n, i) for i, n in seen.items()), key=lambda c: c[0].lower())
                    return (users_html(people, accounts.book.limit), traces_html(entries, log_path=str(path)),
                            gr.update(choices=choices, value=user_id),
                            gr.update(visible=any(u["id"] == user_id for u in people)))

                def unblock(filter_mode: str, user_id: str, profile: gr.OAuthProfile | None = None):
                    if accounts is not None and accounts.is_admin(profile) and user_id:
                        accounts.book.unblock(user_id)
                    return traces_view(filter_mode, user_id, profile)

                t_in, t_out = [t_filter, t_user], [t_people, t_view, t_user, t_unblock]
                t_filter.change(traces_view, t_in, t_out, api_visibility="private")
                t_user.input(traces_view, t_in, t_out, api_visibility="private")
                t_refresh.click(traces_view, t_in, t_out, api_visibility="private")
                traces_tab.select(traces_view, t_in, t_out, api_visibility="private")
                account_out = [gate, door, t_open, t_closed]
                t_unblock.click(unblock, t_in, t_out, api_visibility="private").then(
                    show_account, None, account_out, api_visibility="private")
                for run in runs:
                    run.then(show_account, None, account_out, api_visibility="private")

            with gr.Tab("Sources", visible=False) as sources_tab:  # show_owner_tabs opens it
                with gr.Column():  # above the table, which is longer than a screen
                    gr.HTML('<p class="nv-hint">Fetch every source and add what is new. This takes a few minutes.</p>')
                    with gr.Row():
                        btn = gr.Button("Collect new papers now", variant="primary", size="md", scale=0, min_width=240)
                    out = gr.HTML()
                stat = gr.HTML()
                btn.click(refresh_now, None, [out, stat, masthead], concurrency_limit=1, api_visibility="private").then(
                    published_choices, None, b_published, api_visibility="private").then(
                    browse, b_inputs, b_out, api_visibility="private").then(
                    landing, None, [stats, map_payload], api_visibility="private").then(
                    post_topic, topic_in, topic_out, api_visibility="private")

            with gr.Tab("About"):
                for kind, content in split_about_mermaid(ABOUT_MD):
                    if kind == "mermaid":
                        gr.HTML(mermaid_html(content), head=MERMAID_HEAD, js_on_load=MERMAID_JS,
                                elem_classes=["nv-about", "nv-flush"])
                    else:
                        gr.Markdown(content, elem_classes="nv-about")

        demo.load(None, js=FOCUS_BOX_JS, api_visibility="private")
        demo.load(published_choices, None, b_published, api_visibility="private")
        demo.load(browse, b_inputs, b_out, api_visibility="private")
        demo.load(status, None, stat, api_visibility="private")
        demo.load(show_account, None, account_out, api_visibility="private")
        demo.load(show_owner_tabs, None, [post_tab, sources_tab], api_visibility="private")
        demo.load(traces_view, t_in, t_out, api_visibility="private")
        demo.load(lambda: masthead_html(store), None, masthead, api_visibility="private")
        demo.load(landing, None, [stats, map_payload], api_visibility="private")
        demo.load(post_topic, topic_in, topic_out, api_visibility="private")
        demo.load(None, None, tz, js="() => new Date().getTimezoneOffset()", api_visibility="private").then(
            offer_example, offered, [chat, offered], api_visibility="private").then(
            render_history, [hist, tz], hist_view, api_visibility="private")
    return demo
