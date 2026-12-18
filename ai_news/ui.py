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
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import gradio as gr

from ai_news.atlas import collection_stats, research_map, topic_of
from ai_news.config import settings as app_settings
from ai_news.fetchers.common import parse_iso
from ai_news.guardrails import get_guardrail_catalog
from ai_news.history import add_entry, find, history_html, make_entry, restore
from ai_news.observability import read_recent_traces
from ai_news.post import (DEFAULT_PICKS, LINKEDIN_LIMIT, OTHER, TOPICS, WEEK_DAYS, category_count, draft_post,
                          fold_preview, topic_matches, topic_spec)
from ai_news.rag.state import Candidate
from ai_news.schema import NewsItem
from ai_news.search import DATE_WINDOWS, highlight, keyword_search
from ai_news.store import CorpusStore

TYPE_CHOICES = [("All", "any"), ("Papers", "paper"), ("Blog posts", "blog")]
EXAMPLES = [
    "What are the latest approaches to scaling test-time compute for reasoning models?",
    "Which new open-weight multimodal models were released this month?",
    "Recent papers on making RAG more faithful with citations",
    "Efficient fine-tuning of LLMs: LoRA and its newer variants",
    "What's new in AI agents that use tools and browse the web?",
]
ABOUT_MD = Path(__file__).with_name("about.md").read_text(encoding="utf-8")
ASK_PLACEHOLDER = "What do you want to read about? (max 200 chars)"
ASK_EMPTY = ("The assistant searches the collection, keeps only what is relevant, "
             "and gives you a short reading list with the reason for each pick.")

FONTS_HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
              '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
              '<link href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;'
              '0,6..72,500;0,6..72,600;1,6..72,400&display=swap" rel="stylesheet">')

# Gradio 6.30 sizes the Spaces iframe itself but stops growing it after a few quick grows (streaming,
# font loads), so the page could not scroll. This reports the real content height to the parent instead.
# It measures content-sized elements: main, .wrap and the columns stretch to the iframe and would feed back.
FIT_JS = """
(() => {
  if (window.__nvFit) return; window.__nvFit = true;
  const measure = () => {
    const root = document.querySelector('.gradio-container');
    if (!root) return 0;
    let bottom = 0;
    for (const el of root.querySelectorAll('main .block, main button, main [role=tablist]')) {
      if (el.offsetParent) bottom = Math.max(bottom, el.getBoundingClientRect().bottom);  // skip hidden tabs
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
    <input class="nv-map-find" type="search" list="nv-map-titles" placeholder="Find a paper by title"
           aria-label="Find a paper by title"><datalist id="nv-map-titles"></datalist>
    <button type="button" class="nv-map-reset">Reset view</button>
  </div>
  <p class="nv-map-hint">Drag to turn, scroll to zoom, right-drag to pan. Click a paper or a topic.</p>
  <aside class="nv-map-card" hidden aria-live="polite"></aside>
  <p class="nv-map-msg">Loading the map…</p>
</section>
"""
# the history panel: a click on a saved question sends its id; expanding a group stays in the browser
HIST_JS = """
element.addEventListener('click', e => {
  const b = e.target.closest('[data-nv-entry]');
  if (b) trigger('click', {entry: b.dataset.nvEntry});
});
"""
HIST_CLEAR_JS = "(h) => (h && h.length && confirm('Clear all saved questions in this browser?')) ? [] : h"
HISTORY_SECRET = os.getenv("HISTORY_SECRET", "ai-research-navigator-history")
SAVED_STEPS = ("<div class='nv-steps-empty'>This is a saved answer, so the assistant did not run again. "
               "Press Ask to run it fresh and see each step here.</div>")
LANDING_JS = ("() => {{ document.querySelector('.nv-landing')?.classList.{op}('nv-off'); "
              "document.querySelector('.nv-desk')?.classList.{op}('nv-asked'); }}")
MAP_JS = r"""
(async () => {
  const root = element.querySelector('.nv-map');
  if (!root || root.dataset.ready) return;
  root.dataset.ready = '1';
  const box = root.querySelector('.nv-map-canvas'), labelsEl = root.querySelector('.nv-map-labels');
  const card = root.querySelector('.nv-map-card'), msg = root.querySelector('.nv-map-msg');
  const find = root.querySelector('.nv-map-find');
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
      obs.observe(document.querySelector('.nv-landing') || document.body, {childList: true, subtree: true});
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
  const list = root.querySelector('#nv-map-titles');
  list.innerHTML = P.map(p => `<option value="${esc(p.t)}">`).join('');

  // colour: papers on a teal ramp by recency (newest strongest), hubs in ink; a selection dims the rest
  const days = P.map(p => Date.parse(p.d) || 0).filter(Boolean);
  // the same 14 days as the strip under the map, ending today (UTC): older papers stay pale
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
  const nodeColor = n => {
    if (lit && !lit.has(n.id)) return pal.dim;
    if (n.hub) return topicColor(n.g);
    if (sel === n) return pal.ink;
    return mix(pal.bg, topicColor(n.g), 0.55 + 0.45 * Math.pow(age(n), 1.2));
  };
  const nodeVal = n => (lit && !lit.has(n.id) ? 0.35 : 1) *
    (n.hub ? 10 + Math.sqrt(n.size) * 2 : 1 + Math.log1p(n.v || 0) * 1.6);
  const linkTouches = l => sel && (l.source === sel || l.target === sel);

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
    .linkVisibility(l => !l.hub || linkTouches(l) || !sel)
    .enableNodeDrag(false)
    .warmupTicks(10)
    .cooldownTicks(120)
    .onNodeClick(n => n.hub ? openTopic(n.g) : openPaper(n.i))
    .onBackgroundClick(() => clear());
  root.graph = () => ({graph: Graph, selected: sel});  // for tests and the browser console
  Graph.d3Force('link').distance(l => l.hub ? 70 : 22).strength(l => l.hub ? 0.06 : 0.25 + (l.w || 0) * 0.3);
  Graph.d3Force('charge').strength(-14);
  Graph.cameraPosition({x: 0, y: 0, z: 820});
  let fitted = false;
  Graph.onEngineStop(() => { if (!fitted) { fitted = true; Graph.zoomToFit(900, 30); } });
  const repaint = () => { Graph.nodeVal(nodeVal).nodeColor(nodeColor).linkColor(Graph.linkColor()).linkWidth(Graph.linkWidth()).linkVisibility(Graph.linkVisibility()); };

  // fly to a node; with the card open, slide the view so the node sits in the part the card leaves free
  // (beside the card on wide screens, above it on phones, where the card fills the lower half)
  const side = window.matchMedia('(min-width: 641px)');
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
      const [dir, amount] = side.matches ? [rt, halfW * (card.offsetWidth + 20) / W]
                                         : [up.map(v => -v), halfH * (card.offsetHeight + 10) / H];
      for (const p of [to, at]) { p.x += dir[0] * amount; p.y += dir[1] * amount; p.z += dir[2] * amount; }
    }
    Graph.cameraPosition(to, at, 1100);
  };
  const paperBtn = i => `<li><button type="button" data-i="${i}">${esc(P[i].t)}</button><span>${meta(P[i])}</span></li>`;
  const show = html => { card.innerHTML = `<button type="button" class="nv-map-x" aria-label="Close">×</button>${html}`; card.hidden = false; };
  function openPaper(i) {
    const p = papers[i];
    sel = p; lit = new Set([p.id, 't' + p.g, ...near[i].map(x => x[0])]);
    repaint(); markDay(null);
    const nb = near[i].slice(0, 8);
    show(`<button type="button" class="nv-map-kicker nv-dot" style="--c:${topicVar(p.g)}" data-g="${p.g}">${esc(T[p.g] ? T[p.g].label : '')}</button>
      <a class="nv-map-title" href="${esc(p.u)}" target="_blank" rel="noopener">${esc(p.t)}</a>
      <p class="nv-map-meta">${meta(p)}</p>
      <p class="nv-map-sub">${nb.length ? 'Nearby papers' : 'No paper sits close to this one'}</p>
      <ol>${nb.map(x => paperBtn(x[0])).join('')}</ol>`);
    fly(p);
  }
  function openTopic(g) {
    if (!T[g]) return;
    const h = hubs[g];
    sel = h; lit = new Set([h.id, ...members[g]]);
    repaint(); markDay(null);
    show(`<p class="nv-map-kicker nv-dot" style="--c:${topicVar(g)}">Topic</p><p class="nv-map-title">${esc(T[g].label)}</p>
      <p class="nv-map-meta">${T[g].size} papers, most upvoted and newest first</p>
      <ol>${members[g].slice(0, 10).map(paperBtn).join('')}</ol>`);
    fly(h);
  }
  function openDay(day, label) {
    const ids = papers.filter(p => p.d === day).map(p => p.i)
      .sort((a, b) => (P[b].v - P[a].v) || P[a].t.localeCompare(P[b].t));
    sel = null; lit = new Set(ids);
    repaint(); markDay(day);
    show(`<p class="nv-map-kicker">Published on</p><p class="nv-map-title">${esc(label || day)}</p>
      <p class="nv-map-meta">${ids.length ? ids.length + (ids.length === 1 ? ' paper' : ' papers') + ' on the map, most upvoted first'
                                           : 'No paper from this day is on the map'}</p>
      <ol>${ids.slice(0, 12).map(paperBtn).join('')}</ol>`);
    if (ids.length) Graph.zoomToFit(900, 60, n => lit.has(n.id));
  }
  // the picked day stays marked in the strip until the selection changes
  const markDay = day => document.querySelectorAll('[data-nv-day]').forEach(b => {
    const on = b.dataset.nvDay === day;
    b.classList.toggle('on', on); b.setAttribute('aria-pressed', on);
  });
  function clear() { sel = null; lit = null; card.hidden = true; repaint(); markDay(null); }
  card.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.classList.contains('nv-map-x')) return clear();
    if (b.dataset.i) openPaper(+b.dataset.i);
    else if (b.dataset.g) openTopic(+b.dataset.g);
  });
  root.querySelector('.nv-map-reset').addEventListener('click', () => { clear(); Graph.zoomToFit(900, 30); });
  const go = () => {
    const q = find.value.trim().toLowerCase();
    if (!q) return;
    const i = P.findIndex(p => p.t.toLowerCase() === q);
    const j = i >= 0 ? i : P.findIndex(p => p.t.toLowerCase().includes(q));
    if (j >= 0) openPaper(j); else show('<p class="nv-map-meta">No paper title contains that.</p>');
  };
  find.addEventListener('change', go);
  find.addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
  // topic chips under the map fly to that topic; a day in the strip under the map lights that day's papers
  const pick = e => {
    const d = e.target.closest('[data-nv-day]');
    if (d) { e.preventDefault(); openDay(d.dataset.nvDay, d.dataset.nvLabel); return; }
    const b = e.target.closest('[data-nv-topic]');
    if (!b) return;
    openTopic(+b.dataset.nvTopic);
    root.scrollIntoView({behavior: 'smooth', block: 'center'});
  };
  document.addEventListener('click', pick);
  document.addEventListener('keydown', e => {
    if ((e.key === 'Enter' || e.key === ' ') && e.target.closest && e.target.closest('[data-nv-day]')) pick(e);
    else if (e.key === 'Escape' && !card.hidden) clear();
  });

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
  const place = () => {
    const cam = Graph.camera(), f = cam.position.clone();
    cam.getWorldDirection(f);
    hubs.forEach((h, g) => {
      const el = labelEls[g], dx = h.x - cam.position.x, dy = h.y - cam.position.y, dz = h.z - cam.position.z;
      const dist = Math.hypot(dx, dy, dz);
      const keep = (dx * f.x + dy * f.y + dz * f.z) > 0 && (top.has(g) || dist < 520 || sel === h) && !(lit && !lit.has(h.id));
      if (!keep) { el.style.display = 'none'; return; }
      const s = Graph.graph2ScreenCoords(h.x, h.y, h.z);
      el.style.display = '';
      el.style.transform = `translate(${s.x}px, ${s.y}px) translate(-50%, -150%)`;
      el.style.opacity = Math.max(0.45, Math.min(1, 1.5 - dist / 1800)).toFixed(2);
    });
  };
  let running = true;
  const loop = () => { if (running) place(); requestAnimationFrame(loop); };
  loop();

  // size to the box; pause drawing while the map is hidden or scrolled away
  const fit = () => { if (box.clientWidth) Graph.width(box.clientWidth).height(box.clientHeight); };
  new ResizeObserver(fit).observe(box); fit();
  new IntersectionObserver(([e]) => {
    running = e.isIntersecting;
    running ? Graph.resumeAnimation() : Graph.pauseAnimation();
  }).observe(root);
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

/* the Ask desk: question + refine on the left, results in the center, the AI's steps on the right */
.nv-desk { gap:32px !important; align-items:flex-start !important; }
.nv-center { min-width:0; }
.nv-pane-h { font-size:13px; font-weight:600; letter-spacing:.06em; text-transform:uppercase;
  color:var(--graphite); margin:4px 0 10px; }
.nv-side .nv-ask textarea { font-size:17px !important; padding:12px 14px !important; }
.nv-side .nv-refine { margin-top:8px; padding-top:14px; border-top:1px solid var(--rule); }
.nv-more, .nv-more button { border:1px solid var(--rule) !important; }
.nv-flush, .nv-flush .html-container { padding:0 !important; }
/* when the three panes wrap (tablets, phones), show the short steps panel before the long results */
@media (max-width: 1100px) { .nv-desk.nv-asked .nv-right { order:2; } .nv-desk.nv-asked .nv-center { order:3; } }

/* question box is the hero */
.nv-ask textarea { font-family:var(--serif) !important; font-size:21px !important; line-height:1.4 !important;
  padding:14px 16px !important; }
.nv-ask .submit-button { background:var(--kept) !important; color:var(--on-kept) !important; font-weight:600;
  border-radius:6px !important; padding:0 20px !important; margin-left:10px; min-height:44px; align-self:center; }
.nv-ask .submit-button:hover { filter:brightness(.92); }
.nv-filters { gap:12px !important; }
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
.nv-traces details summary { cursor:pointer; font-size:12px; color:var(--graphite); }
.nv-traces details pre { margin:6px 0 0; padding:8px; max-width:420px; max-height:220px; overflow:auto;
  font-size:12px; background:var(--field); border:1px solid var(--rule); border-radius:4px; white-space:pre-wrap; }

/* answer prose */
.nv-answer { font-family:var(--serif); font-size:17px; line-height:1.55; color:var(--ink); }
.nv-answer .nv-prose { max-width:68ch; }
.nv-answer .nv-prose p, .nv-answer .nv-prose li { font-family:var(--serif) !important; font-size:17px !important;
  line-height:1.55 !important; }
.nv-answer > .nv-hint, .nv-answer .nv-hint { font-family:var(--serif); font-size:17px !important; }
button.nv-reset, .nv-reset button { border:1px solid var(--rule) !important; padding:6px 14px !important;
  font-size:13px; }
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

/* result rows (search, latest) */
.nv-rows { max-width:860px; }
.nv-rows .nv-count { font-size:15px; color:var(--graphite); margin:4px 0 8px; }
.nv-item { padding:14px 0; border-top:1px solid var(--rule); }
.nv-item .t { font-family:var(--serif); font-size:21px; line-height:1.3; font-weight:500; }
.nv-item .s { font-size:15px; line-height:1.55; color:var(--ink); margin:6px 0 0; max-width:75ch; }
.nv-item mark { background:color-mix(in srgb, var(--kept) 14%, transparent); color:inherit;
  padding:0; border-radius:2px; }
.nv-kind { display:inline-block; width:.9em; text-align:center; margin-right:4px; color:var(--graphite); }

/* latest, by day */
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

/* landing: before the first question the right pane holds the map's trend and topic legend (.nv-idle);
   once asked, the right pane switches to the steps sieve (.nv-steps) and the list filters appear */
.nv-desk:not(.nv-asked) :is(.nv-steps, .nv-refine, .nv-reset) { display:none !important; }
.nv-desk.nv-asked .nv-idle { display:none !important; }
.nv-idle-note { font-size:15px; line-height:1.55; color:var(--graphite); margin:4px 0 8px; max-width:38ch; }
.nv-landing, .nv-land-side { gap:0 !important; }
.nv-landing.nv-off { display:none !important; }
.nv-land-h { font-family:var(--serif); font-weight:500; font-size:21px; color:var(--ink); margin:0; }
.nv-land-note { font-size:13px; color:var(--graphite); margin:2px 0 12px; max-width:68ch; }
.nv-map-intro { margin-top:20px; }

/* the trend strip in the right pane: papers per day, coloured on the map's own recency ramp */
.nv-trend { margin-top:0; }
.nv-trend > .nv-trend-line:first-child { margin-top:0; }
.nv-chart { position:relative; }
.nv-bars { position:relative; display:flex; align-items:flex-end; gap:3px; height:56px;
  border-bottom:1px solid var(--graphite); }
.nv-bar { position:relative; flex:1 1 0; height:100%; display:flex; align-items:flex-end; outline:none;
  cursor:pointer; }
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
.nv-xlabs .mid { text-align:center; }
.nv-right .nv-xlabs .mid { display:none; }
.nv-trend-line { font-family:var(--serif); font-size:17px; line-height:1.55; color:var(--ink);
  margin:12px 0 2px; max-width:68ch; }
.nv-chart-table { margin-top:4px; font-size:13px; color:var(--graphite); }
.nv-chart-table summary { cursor:pointer; }
.nv-chart-table table { border-collapse:collapse; margin-top:6px; font-variant-numeric:tabular-nums; }
.nv-chart-table td, .nv-chart-table th { padding:2px 14px 2px 0; text-align:left; }
.nv-topics { display:flex; flex-wrap:wrap; gap:8px; margin:0; padding:0; list-style:none; }
.nv-topics button { display:inline-flex; align-items:center; max-width:100%; text-align:left;
  font-size:13px; padding:5px 10px; border:1px solid var(--rule); border-radius:999px;
  background:var(--field); color:var(--ink); cursor:pointer; }
.nv-topics button:hover { border-color:var(--kept); }
.nv-topics button span { color:var(--graphite); margin-left:6px; font-variant-numeric:tabular-nums; }

.nv-map { position:relative; height:clamp(480px, 68vh, 760px); border:1px solid var(--rule); border-radius:4px; overflow:hidden;
  background:var(--paper); }
.nv-map-canvas { position:absolute; inset:0; }
.nv-map-labels { position:absolute; inset:0; pointer-events:none; overflow:hidden; }
.nv-map-label { position:absolute; left:0; top:0; pointer-events:auto; cursor:pointer; white-space:nowrap;
  font-size:12px; font-weight:600; letter-spacing:.01em; color:var(--ink); padding:2px 7px; border-radius:3px;
  border:none; background:color-mix(in srgb, var(--paper) 78%, transparent); }
.nv-map-label:hover { color:var(--kept); }
.nv-map-bar { position:absolute; top:10px; left:10px; right:10px; display:flex; gap:8px; z-index:2;
  pointer-events:none; }
.nv-map-bar > * { pointer-events:auto; }
@media (min-width: 641px) {  /* the open card sits on the right: keep the bar beside it */
  .nv-map:has(.nv-map-card:not([hidden])) .nv-map-bar { right:calc(min(340px, 100% - 20px) + 20px); } }
.nv-map-find { flex:0 1 320px; min-width:0; font-size:14px; padding:6px 10px; border:1px solid var(--rule);
  border-radius:4px; background:var(--field); color:var(--ink); }
.nv-map-reset { font-size:13px; padding:6px 12px; border:1px solid var(--rule); border-radius:4px;
  background:var(--field); color:var(--ink); cursor:pointer; white-space:nowrap; }
.nv-map-hint { position:absolute; left:10px; bottom:8px; margin:0; font-size:12px; color:var(--graphite);
  pointer-events:none; z-index:2; }
.nv-map-msg { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; margin:0;
  font-family:var(--serif); font-size:17px; color:var(--graphite); text-align:center; padding:24px; }
.nv-map-msg[hidden] { display:none; }
.nv-map-card { position:absolute; top:10px; right:10px; bottom:10px; width:min(340px, calc(100% - 20px));
  overflow-y:auto; z-index:3; padding:14px 16px; border:1px solid var(--rule); border-radius:4px; text-align:left;
  background:color-mix(in srgb, var(--paper) 94%, transparent); }
.nv-map-card[hidden] { display:none; }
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

/* the question history, under the examples on the Ask tab */
.nv-hist-head { align-items:center !important; justify-content:space-between !important; margin-top:20px;
  padding-top:14px; border-top:1px solid var(--rule); flex-wrap:nowrap !important; }
.nv-hist-h { font-family:var(--serif); font-weight:500; font-size:19px; color:var(--ink); margin:0; }
.nv-hist-head > * { flex:0 1 auto !important; min-width:0 !important; width:auto !important; }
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
.nv-post-head { font-size:15px; color:var(--graphite); margin:4px 0 8px; max-width:60ch; }
.nv-picks label { align-items:flex-start !important; width:100%; padding:8px 4px !important;
  border-top:1px solid var(--rule); border-radius:0 !important; background:transparent !important; }
.nv-picks label span { font-family:var(--serif); font-size:16px; line-height:1.4; color:var(--ink); }
.nv-picks .wrap { gap:0 !important; flex-direction:column; }
.nv-post-text textarea { font-size:15px !important; line-height:1.55 !important; }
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
  .nv-map { height:440px; }
  .nv-map-hint { display:none; }
  .nv-map-card { top:auto; height:55%; }
  .nv-xlabs .mid { display:none; }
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
    if not s["total"]:
        line = ("The collection is being gathered. This takes a few minutes after the app starts; "
                "Keyword search and the assistant will work once it is ready.")
    else:
        line = (f"{s['total']:,} papers and posts from arXiv, Hugging Face Daily Papers and AI lab blogs, "
                f"updated {ago(s['last_refresh'])}.")
    options = "".join(f'<option value="{v}">{label}</option>' for v, label in THEMES)
    menu = (f'<label class="nv-theme">Theme <select class="nv-theme-pick" aria-label="Colour theme">{options}'
            f'</select></label>')
    return f'<header class="nv-masthead"><h1>AI Research Navigator</h1><p>{line}</p>{menu}</header>'


# ---------------------------------------------------------------- landing: stats, papers per day, topics
def _week_change(week: int, prev: int) -> str:
    if not prev:
        return "the first week collected" if week else ""
    diff = week - prev
    if diff == 0:
        return f"same as the week before ({prev:,})"
    pct = round(abs(diff) / prev * 100)
    return f"{'up' if diff > 0 else 'down'} {pct}% on the week before ({prev:,})"


def papers_chart(days: list[tuple[date, int, int]]) -> str:
    """Papers per publication day as HTML bars (they keep real text sizes at any width), with a table view."""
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
        # the same paper-to-teal ramp as the map's points, so the strip doubles as the map's legend
        tone = round(100 * (i / (n - 1)) ** 1.5) if n > 1 else 100
        bars.append(f'<span class="nv-bar{" today" if d == today else ""}" role="button" tabindex="0" '
                    f'data-nv-day="{d.isoformat()}" data-nv-label="{label}" aria-label="{tip}. Show on the map">'
                    f'<i style="height:{max(4, 100 * papers / top) if papers else 0:.1f}%;--tone:{tone}%"></i>'
                    f'<span class="tip">{tip}</span></span>')
    xlabs = (f'<span>{days[0][0].strftime("%-d %b")}</span><span class="mid">older days paler, '
             f'newer stronger</span><span>{today.strftime("%-d %b")}</span>')
    total = sum(p for _, p, _ in days)
    best = max(days, key=lambda x: x[1])
    rows_ = "".join(f"<tr><td>{d.strftime('%a %-d %b')}</td><td>{p:,}</td><td>{b:,}</td></tr>"
                    for d, p, b in reversed(days))
    return (f'<div class="nv-chart" role="group" aria-label="{total:,} papers over the last {n} days, '
            f'busiest on {best[0].strftime("%-d %b")} with {best[1]:,}">'
            f'<div class="nv-bars">{"".join(bars)}</div><div class="nv-xlabs">{xlabs}</div></div>'
            f'<details class="nv-chart-table"><summary>Show as a table</summary><table><thead><tr><th>Day</th>'
            f'<th>Papers</th><th>Blog posts</th></tr></thead><tbody>{rows_}</tbody></table></details>')


def map_intro_html(topics: list[dict]) -> str:
    """The caption under the research map, with the largest topics as fly-to chips."""
    biggest = sorted(enumerate(topics), key=lambda gt: -gt[1]["size"])[:8]
    chips = "".join(f'<li><button type="button" class="nv-dot" style="--c:{topic_var(t.get("slot"))}" '
                    f'data-nv-topic="{g}">{html.escape(t["label"])}<span>{t["size"]:,}</span></button></li>'
                    for g, t in biggest)
    pick = f' Pick a topic to fly there:</p><ul class="nv-topics">{chips}</ul>' if chips else "</p>"
    return (f'<section class="nv-map-intro"><h2 class="nv-land-h">Map of the papers</h2><p class="nv-land-note">'
            f'Every paper is a point, placed by what it is about. Papers on the same subject cluster around a '
            f'topic, named by its most typical title words. Related topics are grouped into fields that share a '
            f'colour; older papers are paler.{pick}</section>')


def landing_html(stats: dict) -> str:
    """What the landing says while the collection is empty; once it has items, the map and strip speak."""
    if not stats["total"]:
        return ('<p class="nv-hint">The collection is being gathered. The map of its papers and the new '
                'papers per day appear here once it is ready.</p>')
    return ""


def trend_html(stats: dict) -> str:
    """The papers-per-day strip under the map, and one sentence on how this week compares with the last."""
    if not stats["total"]:
        return ""
    days = stats["days"]
    week, prev = stats["week"], stats["prev_week"]
    change = _week_change(week, prev)
    line = f"{_plural(week, 'new paper')} in the last 7 days" + (f", {change}" if change else "") + "."
    best = max(days, key=lambda x: x[1])
    if not best[1]:  # nothing in the window: say so plainly instead of drawing an empty strip
        newest = stats.get("newest")
        since = f" The newest is from {newest.strftime('%A %-d %B')}." if newest else ""
        return (f'<section class="nv-trend" aria-label="New papers per day, last {len(days)} days">'
                f'<p class="nv-trend-line">No new papers in the last {len(days)} days.{since}</p>'
                f'<p class="nv-land-note">The Sources tab shows when the collection was last updated.</p></section>')
    line += f" Busiest day: {best[0].strftime('%A %-d %B')}, with {_plural(best[1], 'paper')}."
    return (f'<section class="nv-trend" aria-label="New papers per day, last {len(days)} days">'
            f'{papers_chart(days)}<p class="nv-trend-line">{line}</p><p class="nv-land-note">By publication '
            f'date; arXiv announces nothing at weekends. Pick a day to see its papers on the map.</p></section>')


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


# ---------------------------------------------------------------- latest, by day
LATEST_DAYS = 10
DAY_PAGE = 50
ALL_DAYS = "all"


def day_groups(items: list[NewsItem], today: date | None = None) -> list[tuple[date, list[NewsItem]]]:
    """Items from the last LATEST_DAYS calendar days (UTC, today included), newest day first. Within a day the
    most upvoted come first, so Daily Papers picks and lab posts sit above the 0-upvote arXiv flood."""
    today = today or datetime.now(timezone.utc).date()
    first = today - timedelta(days=LATEST_DAYS - 1)
    days: dict[date, list[NewsItem]] = {}
    for it in items:
        try:
            d = parse_iso(it.published).astimezone(timezone.utc).date()
        except Exception:
            continue
        if first <= d <= today:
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
        more = (f'<p class="more">Showing the top {per_day} of {len(items):,}. Pick this day under Day to see '
                f'them all.</p>' if len(items) > per_day else "")
        out.append(f'<section class="nv-day">{day_heading(d, items)}'
                   f'{"".join(row(it) for it in items[:per_day])}{more}</section>')
    return f'<div class="nv-rows">{"".join(out)}</div>'


def latest_day_html(d: date, items: list[NewsItem], shown: int) -> str:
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


def _ref_item(n: int, c: Candidate) -> str:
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
                    summarized: int = 0) -> str:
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
    if any(c.get("relevance") is not None for c in refs):
        head += " · match % is how relevant the reranker judges each one to your question"
    items = "".join(_ref_item(n, c) for n, c in view[:shown])
    body = f"<ol>{items}</ol>" if items else '<p class="empty">No reference matches these filters.</p>'
    return (f'<section class="nv-refs"><h2>References</h2><p class="nv-count">{head}</p>{weak_warning(refs)}'
            f'{body}</section>')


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
        f'<table><thead><tr><th>UTC time</th><th>Source</th><th>Prompt (PII-redacted)</th>'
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


def answer_md(question: str, body: str, earlier: list[tuple[str, str]], note: str = "") -> str:
    note = f"<p class='nv-note'>{html.escape(note)}</p>\n\n" if note else ""
    md = f"<div class='nv-prose'>\n\n### {html.escape(question)}\n\n{note}{body}\n\n</div>"
    if earlier:
        items = "\n\n".join(f"**{html.escape(q)}**\n\n{a}" for q, a in reversed(earlier))
        md += f"\n\n<details><summary>Earlier in this session ({len(earlier)})</summary>\n\n{items}\n\n</details>"
    return md


# ---------------------------------------------------------------- layout
# ---------------------------------------------------------------- the Post tab: a weekly LinkedIn roundup
POST_INTRO = ("Pick a topic to get a LinkedIn post about its papers and blog posts from the last 7 days. "
              "Tick or untick items to change the post, edit the text if you like, then copy it.")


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


def post_meta_html(text: str, note: str = "") -> str:
    """Length against LinkedIn's limit, what shows before "see more", and any note from the last action."""
    n = len(text or "")
    over = n > LINKEDIN_LIMIT
    count = (f'<span class="{"over" if over else ""}">{n:,} of {LINKEDIN_LIMIT:,} characters'
             f'{" — shorten it before posting" if over else ""}.</span>')
    fold = (f' Readers see this before "see more": <q>{html.escape(fold_preview(text))}</q>' if text else "")
    note = f'<p class="nv-post-note">{html.escape(note)}</p>' if note else ""
    return f'<div class="nv-post-meta"><p>{count}{fold}</p>{note}</div>'


def build_ui(store: CorpusStore, source_names: list[str], assistant_fn: Callable,
             refresh_fn: Callable[[], str], pull_mode: bool = False,
             polish_fn: Callable[[str], tuple[str, str]] | None = None) -> gr.Blocks:

    def search(query: str, sources: list[str], source_type: str, window: str, sort: str) -> str:
        """Keyword (BM25) search over collected AI papers and posts. Quote a phrase to require it verbatim.

        Args:
            query: keywords, e.g. 'mixture of experts "load balancing"'
            sources: restrict to these sources (empty = all)
            source_type: "any", "paper" or "blog"
            window: one of "Any time", "Last 24 hours", "Last 3 days", "Last week", "Last month", "Last 3 months"
            sort: "relevance", "date" or "upvotes"
        """
        return search_page(query, sources, source_type, window, sort, SEARCH_PAGE)[0]

    def search_page(query: str, sources: list[str], source_type: str, window: str, sort: str,
                    shown: int) -> tuple[str, int]:
        hits = keyword_search(store, query, sources or None, source_type, DATE_WINDOWS.get(window), sort)
        n = len(hits)
        line = f"{n:,} result{'s' if n != 1 else ''}" + (f", showing the first {shown:,}" if n > shown else "")
        return rows([h[0] for h in hits[:shown]], query, line), n

    def search_more(query, sources, source_type, window, sort, shown):
        shown = int(shown or 0) + SEARCH_PAGE
        out, n = search_page(query, sources, source_type, window, sort, shown)
        return out, shown, gr.update(visible=n > shown)

    def search_reset(query, sources, source_type, window, sort):
        n = len(keyword_search(store, query, sources or None, source_type, DATE_WINDOWS.get(window), sort))
        return SEARCH_PAGE, gr.update(visible=n > SEARCH_PAGE)

    def refine(results: dict, sort: str, source_type: str, window: str, sources: list[str], shown: int = REF_PAGE):
        refs = (results or {}).get("refs", [])
        return (references_html(refs, sort, source_type, window, sources, shown, (results or {}).get("summarized", 0)),
                shown, gr.update(visible=has_more(refs, shown, sort, source_type, window, sources)))

    def render_history(hist: list, tz: int, active: str | None = None) -> str:
        return history_html(hist, tz_offset_min=int(tz or 0), active=active)

    def save_history(conv: list, results: dict, hist: list, tz: int):
        """After an answer: keep the question, the answer and a compact copy of its references."""
        turns = [m for m in conv or [] if isinstance(m, dict)]
        if len(turns) < 2 or turns[-1].get("role") != "assistant" or not (results or {}).get("refs"):
            return hist, render_history(hist, tz), None  # nothing to keep (an error, or no references)
        entry = make_entry(str(turns[-2].get("content", "")), str(turns[-1].get("content", "")), results)
        hist = add_entry(hist, entry)
        return hist, render_history(hist, tz, entry["id"]), entry["id"]

    def restore_history(evt: gr.EventData, hist: list, tz: int):
        """A saved question was clicked: bring back its answer and references without running the model."""
        entry = find(hist, str(getattr(evt, "entry", "") or (evt._data or {}).get("entry", "")))
        if entry is None:
            return (gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                    render_history(hist, tz), None)
        body, saved, conv, note = restore(entry, int(tz or 0))
        return (answer_md(entry["q"], body, [], note), references_html(saved["refs"], shown=REF_PAGE,
                                                                       summarized=saved["summarized"]),
                SAVED_STEPS, entry["q"], conv, saved, REF_PAGE, render_history(hist, tz, entry["id"]), entry["id"])

    def refine_more(results, sort, source_type, window, sources, shown):
        return refine(results, sort, source_type, window, sources, int(shown or 0) + REF_PAGE)

    def latest_groups(sources, source_type):
        # one extra day: keyword_search's window is rolling, day_groups cuts at calendar days
        hits = keyword_search(store, "", sources or None, source_type, LATEST_DAYS + 1, "date")
        return day_groups([h[0] for h in hits])

    def latest(sources: list[str], source_type: str, day: str = ALL_DAYS, per_day: float = 10) -> str:
        """Papers and posts from the last 10 days, grouped by publication date (UTC), most upvoted first.

        Args:
            sources: source names to keep; empty means all
            source_type: "any", "paper" or "blog"
            day: "all" for every day (top `per_day` each), or one date as YYYY-MM-DD for that whole day
            per_day: how many items to show under each date when day is "all"
        """
        return latest_page(sources, source_type, day, per_day, DAY_PAGE)[0]

    def latest_page(sources, source_type, day, per_day, shown) -> tuple[str, int]:
        groups = latest_groups(sources, source_type)
        if not day or day == ALL_DAYS:
            return latest_html(groups, int(per_day)), 0
        items = next((g for d, g in groups if d.isoformat() == day), [])
        return latest_day_html(date.fromisoformat(day), items, int(shown)), len(items)

    def latest_more(sources, source_type, day, per_day, shown):
        shown = int(shown or 0) + DAY_PAGE
        out, n = latest_page(sources, source_type, day, per_day, shown)
        return out, shown, gr.update(visible=n > shown)

    def latest_reset(sources, source_type, day, per_day):
        return DAY_PAGE, gr.update(visible=latest_page(sources, source_type, day, per_day, DAY_PAGE)[1] > DAY_PAGE)

    def latest_days():
        days = [(f'{d.strftime("%a %-d %b")} ({len(g):,})', d.isoformat()) for d, g in latest_groups(None, "any")]
        return gr.update(choices=[(f"All {LATEST_DAYS} days", ALL_DAYS)] + days, value=ALL_DAYS)

    def status() -> str:
        """Collection size, last update time and the health of each source."""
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
                 "dataset; this app downloads the latest copy weekly (or on demand below)." if pull_mode else
                 "This app collects new items on a weekly schedule (or on demand below).")
        return (f'<div class="nv-sources"><p class="nv-hint">{s["total"]:,} items, updated {ago(s["last_refresh"])}. '
                f'{where}</p><table><thead><tr><th>Source</th><th style="text-align:right">Items</th>'
                f'<th>Last update</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div>')

    def refresh_now() -> tuple[str, str, str]:
        """Update the collection now: fetch all sources (fetch mode, takes minutes) or download the latest
        copy from the Hugging Face dataset (pull mode)."""
        msg = refresh_fn()
        return f'<p class="nv-hint">{html.escape(msg)}</p>', status(), masthead_html(store)

    def map_data(*_) -> dict:  # Gradio passes the JS call's arguments; this takes none
        """The research map (topics, papers, links); fetched by the map's own script, not part of the API."""
        return research_map(store, max_age_days=app_settings.map_refresh_days)

    def landing() -> tuple[str, str, str, str]:
        s = collection_stats(store)
        m = research_map(store, max_age_days=app_settings.map_refresh_days)
        return map_intro_html(m["topics"]), landing_html(s), trend_html(s), map_payload_html(m)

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

    def post_topic(topic: str, custom: str):
        """A topic was picked: list the week's best matches, tick the top few and draft the post."""
        name, spec = topic_spec(topic, custom)
        matches = [it for it, _ in topic_matches(store, spec["query"], spec["categories"])] if name else []
        shown = [it.id for it in matches]
        picked = shown[:DEFAULT_PICKS]
        text = _post_for(topic, custom, picked, shown)
        return (picks_head(len(shown), name), gr.update(choices=[(pick_label(it), it.id) for it in matches],
                                                        value=picked),
                shown, text, post_meta_html(text))

    def post_rebuild(topic: str, custom: str, picked_ids: list[str], shown: list[str]):
        text = _post_for(topic, custom, picked_ids, shown)
        return text, post_meta_html(text)

    def post_find(query: str, picked_ids: list[str], shown: list[str]):
        """Add this week's keyword matches to the end of the list, unticked."""
        found = [it for it, _ in keyword_search(store, query, days=WEEK_DAYS, limit=10)] if query.strip() else []
        new = [it.id for it in found if it.id not in shown]
        shown = shown + new
        note = (f"Added {len(new)} from this week to the end of the list; tick them to use them." if new else
                "Nothing new from this week matches that." if query.strip() else "")
        return (gr.update(choices=[(pick_label(it), it.id) for it in _picked(shown)], value=picked_ids or []),
                shown, "" if new else query, f'<p class="nv-post-note">{html.escape(note)}</p>' if note else "")

    def post_polish(text: str):
        if polish_fn is None:
            return text, post_meta_html(text, "Rewriting needs the AI model, which is not loaded here.")
        out, note = polish_fn(text)
        return out, post_meta_html(out, note or "Rewritten with AI. Check it before posting.")

    def weekly_post(topic: str = "Computer vision") -> str:
        """A ready-to-post LinkedIn roundup of the last 7 days' papers and blog posts on a topic.

        Args:
            topic: one of the preset topics (e.g. "Computer vision", "Time series forecasting") or any free text
        """
        preset = topic if topic in TOPICS else OTHER
        return post_topic(preset, topic)[3]

    with gr.Blocks(title="AI Research Navigator") as demo:
        masthead = gr.HTML(masthead_html(store))
        with gr.Tabs():
            with gr.Tab("Ask"):
                with gr.Row(elem_classes="nv-desk", equal_height=False):
                    with gr.Column(scale=1, min_width=260, elem_classes="nv-side"):
                        msg = gr.Textbox(placeholder=ASK_PLACEHOLDER, show_label=False, lines=3, max_lines=8,
                                         elem_classes="nv-ask", autofocus=True)
                        ask = gr.Button("Ask", variant="primary")
                        gr.HTML(f'<p class="nv-idle-note">{ASK_EMPTY}</p>', elem_classes=["nv-flush", "nv-idle"])
                        gr.Examples(EXAMPLES, inputs=msg, label="Or try one of these")
                        with gr.Row(elem_classes="nv-hist-head"):
                            gr.HTML('<h2 class="nv-hist-h">Your questions</h2>', elem_classes="nv-flush")
                            hist_clear = gr.Button("Clear", size="sm", variant="secondary", elem_classes="nv-hist-clear")
                        hist_view = gr.HTML(history_html([]), js_on_load=HIST_JS, elem_classes="nv-flush")
                        with gr.Column(elem_classes="nv-refine"):
                            gr.HTML('<p class="nv-pane-h">Refine the list</p>', elem_classes="nv-flush")
                            a_sort = gr.Dropdown(REF_SORTS, value="relevance", label="Sort by")
                            a_type = gr.Radio(TYPE_CHOICES, value="any", label="Type")
                            a_window = gr.Dropdown(list(DATE_WINDOWS), value="Any time", label="Published")
                            a_sources = gr.Dropdown(source_names, multiselect=True, label="Sources",
                                                    info="Empty means all")
                        start_over = gr.Button("Start a new conversation", size="sm", variant="secondary",
                                               elem_classes="nv-reset")
                    with gr.Column(scale=3, min_width=380, elem_classes="nv-center"):
                        answer = gr.Markdown("", elem_classes="nv-answer")
                        refs = gr.HTML(elem_classes="nv-flush")
                        more = gr.Button("Show more references", size="sm", variant="secondary", visible=False,
                                         elem_classes="nv-more")
                        # shown until a question is asked; hidden by a CSS class so the 3D map stays mounted
                        with gr.Column(elem_classes="nv-landing"):
                            gr.HTML(MAP_HTML, head=MAP_HEAD, js_on_load=MAP_JS, server_functions=[map_data],
                                    elem_classes="nv-flush")
                            map_payload = gr.HTML("", elem_classes="nv-flush")  # populated privately by demo.load
                            stats = gr.HTML(elem_classes="nv-flush")  # only says something while empty
                    # third panel on the right: map legend + topics on landing, assistant steps once asked
                    with gr.Column(scale=1, min_width=280, elem_classes="nv-right"):
                        with gr.Column(elem_classes=["nv-idle", "nv-land-side"]):
                            trend = gr.HTML(elem_classes="nv-flush")  # papers-per-day strip: the map's legend
                            map_intro = gr.HTML(elem_classes="nv-flush")
                        with gr.Column(elem_classes="nv-steps"):
                            gr.HTML('<p class="nv-pane-h">What the assistant did</p>', elem_classes="nv-flush")
                            sieve = gr.HTML(STEPS_EMPTY, elem_classes="nv-flush")
                conv = gr.State([])
                results = gr.State({})
                shown = gr.State(REF_PAGE)
                # the question history lives in the visitor's browser (localStorage), never on the server
                # a fixed key: Gradio's default is random per start, which would wipe every visitor's history
                # whenever the Space restarts. The data never leaves the visitor's browser either way.
                hist = gr.BrowserState([], storage_key="nv-ask-history", secret=HISTORY_SECRET)
                hist_active = gr.State(None)
                tz = gr.State(0)  # the browser's getTimezoneOffset(), to group by the visitor's own days
                # History and results live in gr.State: hidden from the API/MCP schema, so callers only pass
                # (message, sources, source_type, window, sort) and can't send a malformed chat history.
                ask_inputs = [msg, conv, a_sources, a_type, a_window, a_sort]
                ask_outputs = [answer, refs, sieve, msg, conv, results, shown]
                view = [results, a_sort, a_type, a_window, a_sources]
                # hide the landing in the browser, registered first: the page runs a trigger's listeners in
                # order and would otherwise hold this one until the answer is done
                for trigger in (msg.submit, ask.click):
                    trigger(None, js=LANDING_JS.format(op="add"), api_visibility="private")
                save = ([conv, results, hist, tz], [hist, hist_view, hist_active])
                msg.submit(assistant_fn, ask_inputs, ask_outputs).then(
                    refine, view, [refs, shown, more], api_visibility="private").then(
                    save_history, *save, api_visibility="private")
                ask.click(assistant_fn, ask_inputs, ask_outputs, api_visibility="private").then(
                    refine, view, [refs, shown, more], api_visibility="private").then(
                    save_history, *save, api_visibility="private")
                hist_view.click(None, js=LANDING_JS.format(op="add"), api_visibility="private")
                hist_view.click(restore_history, [hist, tz], ask_outputs + [hist_view, hist_active],
                                api_visibility="private").then(
                    refine, view, [refs, shown, more], api_visibility="private")
                hist_clear.click(None, [hist], [hist], js=HIST_CLEAR_JS, api_visibility="private").then(
                    render_history, [hist, tz], hist_view, api_visibility="private")
                for comp in (a_sort, a_type, a_window, a_sources):
                    comp.change(refine, view, [refs, shown, more], api_visibility="private")
                more.click(refine_more, view + [shown], [refs, shown, more], api_visibility="private")
                start_over.click(None, js=LANDING_JS.format(op="remove"), api_visibility="private")
                start_over.click(lambda: ("", "", STEPS_EMPTY, "", [], {},
                                          REF_PAGE, gr.update(visible=False)), None,
                                 ask_outputs + [more], api_visibility="private").then(
                    render_history, [hist, tz], hist_view, api_visibility="private")

            with gr.Tab("Search"):
                q = gr.Textbox(placeholder='Keywords, e.g. diffusion "video editing"', show_label=False,
                               submit_btn="Search", elem_classes="nv-ask")
                with gr.Row(elem_classes="nv-filters"):
                    s_sources = gr.Dropdown(source_names, multiselect=True, label="Sources", info="Empty means all")
                    s_type = gr.Radio(TYPE_CHOICES, value="any", label="Type")
                    s_window = gr.Dropdown(list(DATE_WINDOWS), value="Any time", label="Published")
                    s_sort = gr.Radio([("Best match", "relevance"), ("Newest", "date"), ("Most upvoted", "upvotes")],
                                      value="relevance", label="Sort by")
                s_results = gr.HTML('<p class="nv-hint">Type keywords and press Enter. Put a phrase in quotes '
                                    'to match it exactly.</p>')
                s_more = gr.Button("Show more results", size="sm", variant="secondary", visible=False,
                                   elem_classes="nv-more")
                s_shown = gr.State(SEARCH_PAGE)
                inputs = [q, s_sources, s_type, s_window, s_sort]
                q.submit(search, inputs, s_results).then(search_reset, inputs, [s_shown, s_more],
                                                          api_visibility="private")
                for comp in (s_sources, s_type, s_window, s_sort):
                    comp.change(search, inputs, s_results, api_visibility="private").then(
                        search_reset, inputs, [s_shown, s_more], api_visibility="private")
                s_more.click(search_more, inputs + [s_shown], [s_results, s_shown, s_more],
                             api_visibility="private")

            with gr.Tab("Latest"):
                with gr.Row(elem_classes="nv-filters"):
                    l_sources = gr.Dropdown(source_names, multiselect=True, label="Sources", info="Empty means all")
                    l_type = gr.Radio(TYPE_CHOICES, value="any", label="Type")
                    l_day = gr.Dropdown([(f"All {LATEST_DAYS} days", ALL_DAYS)], value=ALL_DAYS, label="Day",
                                        info="Pick a day to see all of it")
                    l_per = gr.Slider(5, 50, value=10, step=5, label="Per day", info=f"With All {LATEST_DAYS} days")
                feed = gr.HTML()
                l_more = gr.Button("Show more from this day", size="sm", variant="secondary", visible=False,
                                   elem_classes="nv-more")
                l_shown = gr.State(DAY_PAGE)
                l_inputs = [l_sources, l_type, l_day, l_per]
                for comp in l_inputs:
                    comp.change(latest, l_inputs, feed, api_visibility="private").then(
                        latest_reset, l_inputs, [l_shown, l_more], api_visibility="private")
                l_more.click(latest_more, l_inputs + [l_shown], [feed, l_shown, l_more], api_visibility="private")

            with gr.Tab("Post"):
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
                        p_text = gr.Textbox(label="Your post", lines=20, max_lines=48, buttons=["copy"],
                                            elem_classes="nv-post-text")
                        p_meta = gr.HTML(post_meta_html(""), elem_classes="nv-flush")
                        with gr.Row(elem_classes="nv-post-actions"):
                            p_polish = gr.Button("Rewrite with AI", variant="secondary", size="sm",
                                                 visible=polish_fn is not None)
                            p_rebuild = gr.Button("Rebuild from the list", variant="secondary", size="sm")
                        gr.HTML('<p class="nv-post-note">Ticking or unticking items rebuilds the post, so make '
                                'text edits last.</p>', elem_classes="nv-flush")
                p_shown = gr.State([])
                topic_in = [p_topic, p_custom]
                topic_out = [p_head, p_picks, p_shown, p_text, p_meta]
                p_topic.change(lambda t: gr.update(visible=t == OTHER), p_topic, p_custom, api_visibility="private")
                p_topic.change(post_topic, topic_in, topic_out, api_visibility="private")
                p_custom.submit(post_topic, topic_in, topic_out, api_visibility="private")
                p_picks.input(post_rebuild, topic_in + [p_picks, p_shown], [p_text, p_meta],
                              api_visibility="private")
                p_rebuild.click(post_rebuild, topic_in + [p_picks, p_shown], [p_text, p_meta],
                                api_visibility="private")
                p_find.submit(post_find, [p_find, p_picks, p_shown], [p_picks, p_shown, p_find, p_found],
                              api_visibility="private")
                p_text.input(lambda t: post_meta_html(t), p_text, p_meta, api_visibility="private")
                p_polish.click(post_polish, p_text, [p_text, p_meta], api_visibility="private")
                gr.api(weekly_post, api_name="weekly_post")

            with gr.Tab("Traces") as traces_tab:
                gr.HTML(guardrails_catalog_html(), elem_classes="nv-flush")
                with gr.Row(elem_classes="nv-filters"):
                    t_filter = gr.Radio(
                        [("All prompts", "all"), ("Flagged / blocked", "flagged"),
                         ("PII detected", "pii"), ("Post rewrites", "polish")],
                        value="all", label="Show",
                    )
                    t_refresh = gr.Button("Refresh", size="sm", variant="secondary")
                t_view = gr.HTML(elem_classes="nv-flush")

                def traces_view(filter_mode: str = "all") -> str:
                    entries = read_recent_traces(
                        app_settings.trace_log_path,
                        limit=app_settings.trace_max_entries,
                        filter_mode=filter_mode,
                    )
                    return traces_html(entries, log_path=str(app_settings.trace_log_path))

                t_filter.change(traces_view, t_filter, t_view, api_visibility="private")
                t_refresh.click(traces_view, t_filter, t_view, api_visibility="private")
                traces_tab.select(traces_view, t_filter, t_view, api_visibility="private")

            with gr.Tab("Sources"):
                stat = gr.HTML()
                btn = gr.Button("Download the latest copy" if pull_mode else "Collect new items now",
                                variant="secondary", size="sm")
                out = gr.HTML()
                btn.click(refresh_now, None, [out, stat, masthead]).then(
                    latest_days, None, l_day, api_visibility="private").then(
                    landing, None, [map_intro, stats, trend, map_payload], api_visibility="private").then(
                    post_topic, topic_in, topic_out, api_visibility="private")

            with gr.Tab("About"):
                for kind, content in split_about_mermaid(ABOUT_MD):
                    if kind == "mermaid":
                        gr.HTML(mermaid_html(content), head=MERMAID_HEAD, js_on_load=MERMAID_JS,
                                elem_classes=["nv-about", "nv-flush"])
                    else:
                        gr.Markdown(content, elem_classes="nv-about")

        demo.load(latest_days, None, l_day, api_visibility="private")
        demo.load(latest, l_inputs, feed, api_name="latest_feed")
        demo.load(status, None, stat, api_name="status")
        demo.load(traces_view, t_filter, t_view, api_visibility="private")
        demo.load(lambda: masthead_html(store), None, masthead, api_visibility="private")
        demo.load(landing, None, [map_intro, stats, trend, map_payload], api_visibility="private")
        demo.load(post_topic, topic_in, topic_out, api_visibility="private")
        demo.load(None, None, tz, js="() => new Date().getTimezoneOffset()", api_visibility="private").then(
            render_history, [hist, tz], hist_view, api_visibility="private")
    return demo
