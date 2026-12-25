"""The four test stages, their saved results, the leaderboard and the recommendation.

Every stage drives the app's own code (`RagNodes`, `TwoStageReranker`, `build_graph`) and, except end to end, gets
fixed inputs, so one model's score never depends on another model's work.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Iterator

from bench import golden, metrics
from bench.backends import BackendError, CachedEmbeddings, Ollama, OllamaChat, free_memory, load_scorer
from bench.golden import Question
from bench.registry import ModelSpec, baseline, resolve, shortlist

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("retrieve", "rerank", "generate", "e2e")
STAGE_NAMES = {"retrieve": "1. Retrieval", "rerank": "2. Reranking", "generate": "3. Answer generation",
               "e2e": "4. End to end"}
PRIMARY = {"retrieve": "ndcg10", "rerank": "ndcg10", "generate": "quality", "e2e": "quality"}
# Shown on the leaderboard, in this order.
COLUMNS = {
    "retrieve": ("ndcg10", "recall10", "recall50", "vector_ndcg10", "mrr", "query_ms", "docs_per_s"),
    "rerank": ("ndcg10", "precision6", "mrr", "seconds"),
    "generate": ("quality", "key_points", "judge_acc", "json_ok", "analyze_acc", "cite_valid", "gap_ok", "format_ok",
                 "cut_off", "output_tokens", "seconds"),
    "e2e": ("quality", "ndcg10", "key_points", "cite_valid", "gap_ok", "blocked_ok", "llm_calls", "rewrites",
            "live_searches", "seconds"),
}
# How the parts add up to "quality". Parts that don't apply to a question are left out and the rest rescaled.
WEIGHTS = {
    "generate": {"key_points": 0.3, "gap_ok": 0.3, "judge_acc": 0.25, "json_ok": 0.15, "cite_valid": 0.1,
                 "analyze_acc": 0.1, "format_ok": 0.1},
    "e2e": {"ndcg10": 0.4, "key_points": 0.4, "cite_valid": 0.2, "gap_ok": 1.0, "blocked_ok": 1.0},
}
RERANK_TOP_K = 25  # the Space's RERANK_STAGE1_TOP_K
MARGIN = 0.05      # a smaller model may score this much lower and still count as "as good"
RESULTS_VERSION = 1  # bump when scoring changes, so old rows are not reused


def out_dir() -> Path:
    return Path(os.getenv("BENCH_DIR") or ROOT / "data" / "bench")


@dataclass(frozen=True)
class Config:
    """One thing to test: the model for a step, or for "e2e" a model for every step."""
    stage: str
    embed: str = ""
    rerank: str = ""
    rerank2: str = ""     # optional second reranker, applied to the first one's best 25
    generate: str = ""
    judge: str = ""       # optional Ollama model that rates how faithful answers are
    cap: int = 10         # e2e: MAX_RETRIEVED_POSTS
    min_relevance: float | None = None  # e2e: None = the app's own value
    grade_skip: float = 0.75            # e2e: GRADE_SKIP_THRESHOLD

    @property
    def label(self) -> str:
        rr = " + ".join(x for x in (self.rerank, self.rerank2) if x)
        if self.stage == "retrieve":
            return self.embed
        if self.stage == "rerank":
            return rr
        judge = f" (judge {self.judge})" if self.judge else ""
        if self.stage == "generate":
            return self.generate + judge
        extra = [f"cap {self.cap}"] if self.cap != 10 else []
        extra += [f"min rel {self.min_relevance:g}"] if self.min_relevance is not None else []
        extra += [f"skip {self.grade_skip:g}"] if self.grade_skip != 0.75 else []
        return " | ".join([self.embed, rr or "no reranker", self.generate, *extra]) + judge

    def models(self) -> list[tuple[str, str]]:
        steps = {"retrieve": ("embed",), "rerank": ("rerank", "rerank2"), "generate": ("generate",),
                 "e2e": ("embed", "rerank", "rerank2", "generate")}[self.stage]
        return [("rerank" if s == "rerank2" else s, getattr(self, s)) for s in steps if getattr(self, s)]


def space_config(stage: str) -> Config:
    """What the Space runs today."""
    first, second = (m.id for m in shortlist("rerank") if m.baseline == "space")
    parts = {"embed": baseline("embed").id, "rerank": first, "rerank2": second, "generate": baseline("generate").id}
    used = {"retrieve": ("embed",), "rerank": ("rerank", "rerank2"), "generate": ("generate",), "e2e": tuple(parts)}
    return Config(stage, **{k: parts[k] for k in used[stage]})


def make_config(stage: str, model: str, **extra) -> Config:
    """A config from a model id. Rerankers can be chained as "first+second"."""
    if stage == "retrieve":
        return Config(stage, embed=model)
    if stage == "rerank":
        first, _, second = (p.strip() for p in model.partition("+"))
        return Config(stage, rerank=first, rerank2=second)
    if stage == "generate":
        return Config(stage, generate=model, **extra)
    raise ValueError("end-to-end configs need a model for every step")


def shortlist_configs(stage: str) -> list[Config]:
    base = space_config(stage)
    if stage == "e2e":
        return [base]
    step = {"retrieve": "embed"}.get(stage, stage)
    return [base] + [c for m in shortlist(step) if (c := make_config(stage, m.id)) != base]


# ------------------------------------------------------------------ results on disk
class Results:
    """Append-only JSONL, one row per question and config. Rows are tied to the golden set's fingerprint."""

    def __init__(self, path: Path | None = None):
        self.path = path or out_dir() / f"results-{golden.fingerprint()}-v{RESULTS_VERSION}.jsonl"
        self.rows: dict[tuple[str, str, str], dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    self.rows[(r["stage"], r["label"], r["qid"])] = r
                except (ValueError, KeyError):  # a line cut short when a run was killed; that question reruns
                    continue

    def done(self, cfg: Config, qid: str) -> bool:
        return (cfg.stage, cfg.label, qid) in self.rows

    def add(self, cfg: Config, qid: str, scores: dict, detail: dict) -> dict:
        row = {"stage": cfg.stage, "label": cfg.label, "qid": qid, "config": asdict(cfg), "at": time.time(),
               "metrics": {k: v for k, v in scores.items() if v is not None}, "detail": detail}
        self.rows[(cfg.stage, cfg.label, qid)] = row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def of(self, stage: str, qids: set[str] | None = None) -> dict[str, dict[str, dict]]:
        """label -> question id -> row"""
        out: dict[str, dict[str, dict]] = {}
        for (st, label, qid), r in self.rows.items():
            if st == stage and (qids is None or qid in qids):
                out.setdefault(label, {})[qid] = r
        return out


# ------------------------------------------------------------------ running
@contextmanager
def _min_relevance(value: float | None):
    """MIN_RELEVANCE is a constant in the app, so trying another value means swapping it for the run."""
    from ai_news.rag import nodes
    old = nodes.MIN_RELEVANCE
    nodes.MIN_RELEVANCE = old if value is None else value
    try:
        yield
    finally:
        nodes.MIN_RELEVANCE = old


def _weighted(stage: str, scores: dict) -> float | None:
    parts = [(w, scores[k]) for k, w in WEIGHTS[stage].items() if scores.get(k) is not None]
    return sum(w * v for w, v in parts) / sum(w for w, _ in parts) if parts else None


def _json_ok(text: str) -> bool:
    from ai_news.rag.nodes import extract_json
    try:
        return isinstance(extract_json(text), (dict, list))
    except ValueError:
        return False


JUDGE_PROMPT = """Sources:
{docs}

Answer:
{answer}

Is every claim in the answer supported by the sources? Return ONLY JSON:
{{"score": <1-5; 5 = fully supported, 3 = some unsupported claims, 1 = mostly invented>, "reason": "<one sentence>"}}"""


class Bench:
    """Runs configs over the golden questions. The three factories can be replaced in tests."""

    def __init__(self, questions: list[Question] | None = None, items: list | None = None,
                 results: Results | None = None, ollama: Ollama | None = None,
                 embeddings: Callable | None = None, scorer: Callable = load_scorer, chat: Callable | None = None,
                 resolver: Callable[[str, str], ModelSpec] = resolve):
        self.questions = questions if questions is not None else golden.load_questions()
        self.items = items if items is not None else golden.load_corpus()
        self.by_id = {i.id: i for i in self.items}
        self.results = results or Results()
        self.ollama = ollama or Ollama()
        self._embeddings = embeddings or (lambda spec: CachedEmbeddings(spec, out_dir() / "cache"))
        self._scorer, self._chat, self._resolve = scorer, chat, resolver

    def applicable(self, stage: str) -> list[Question]:
        if stage == "e2e":
            return self.questions
        if stage == "generate":
            return [q for q in self.questions if q.kind != "blocked"]
        return [q for q in self.questions if q.ranked]

    def run(self, configs: list[Config], force: bool = False) -> Iterator[dict]:
        """Yields {"event": "start" | "row" | "error" | "end", ...}. A failing model never stops the others."""
        for cfg in configs:
            todo = [q for q in self.applicable(cfg.stage) if force or not self.results.done(cfg, q.id)]
            total = len(self.applicable(cfg.stage))
            yield {"event": "start", "config": cfg, "todo": len(todo), "total": total}
            failed = 0
            if todo:
                try:
                    with getattr(self, f"_{cfg.stage}")(cfg) as score:
                        streak = 0
                        for n, q in enumerate(todo, 1):
                            try:
                                scores, detail = score(q)
                            except BackendError as e:
                                failed, streak = failed + 1, streak + 1
                                yield {"event": "error", "config": cfg, "qid": q.id, "message": str(e)}
                                if streak == 3:  # the backend is down, not one unlucky question
                                    failed += len(todo) - n
                                    break
                                continue
                            streak = 0
                            row = self.results.add(cfg, q.id, scores, detail)
                            yield {"event": "row", "config": cfg, "qid": q.id, "n": n, "todo": len(todo), "row": row}
                except BackendError as e:
                    failed = len(todo)
                    yield {"event": "error", "config": cfg, "qid": None, "message": str(e)}
                except Exception as e:  # e.g. an incompatible model: report it and go on to the next
                    failed = len(todo)
                    yield {"event": "error", "config": cfg, "qid": None, "message": f"{type(e).__name__}: {e}"[:300]}
                finally:
                    free_memory()
            yield {"event": "end", "config": cfg, "failed": failed}

    # ---- loading
    def _spec(self, step: str, model_id: str) -> ModelSpec:
        try:
            return self._resolve(step, model_id)
        except Exception as e:
            raise BackendError(f"{model_id}: {e}"[:300]) from e

    def _load_scorers(self, cfg: Config):
        from ai_news.reranker import TwoStageReranker
        if not cfg.rerank:
            return None
        first = self._scorer(self._spec("rerank", cfg.rerank))
        second = self._scorer(self._spec("rerank", cfg.rerank2)) if cfg.rerank2 else None
        return TwoStageReranker(stage1_scorer=first, stage2_scorer=second, stage2_model_id=None,
                                stage1_top_k=RERANK_TOP_K)

    @contextmanager
    def _llm(self, model_id: str):
        if self._chat:
            yield self._chat(model_id)
            return
        name = self._spec("generate", model_id).ollama
        if not self.ollama.has(name):
            raise BackendError(f"{name} is not downloaded yet. Run: ollama pull {name}")
        try:
            yield OllamaChat(self.ollama, name)
        finally:
            self.ollama.unload(name)

    # ---- stage 1
    @contextmanager
    def _retrieve(self, cfg: Config):
        from ai_news.rag.nodes import RagNodes
        from ai_news.search import passes_filters
        emb = self._embeddings(self._spec("embed", cfg.embed))
        store = golden.build_store(emb, self.items)
        nodes = RagNodes(None, store, max_retrieved=100)
        speed = {"query_ms": self._query_ms(emb), "docs_per_s": getattr(emb, "docs_per_s", None)}

        def score(q: Question) -> tuple[dict, dict]:
            text = q.search_text
            vec = [it.id for it, _ in store.vector_search(text, k=len(self.items))
                   if passes_filters(it, None, q.source_type, q.days)]
            # One pool of 100 answers every smaller size too: the cap only cuts the same ranked list shorter.
            hyb = [c["id"] for c in nodes.retrieve({"question": text, "queries": [text], "days": q.days,
                                                    "source_type": q.source_type})["candidates"]]
            g = q.grades
            return ({"ndcg10": metrics.ndcg(hyb, g), "mrr": metrics.mrr(hyb, g),
                     **{f"recall{k}": metrics.recall(hyb, g, k) for k in (10, 50, 100)},
                     "vector_ndcg10": metrics.ndcg(vec, g), "vector_recall10": metrics.recall(vec, g, 10), **speed},
                    {"top": hyb[:10], "unlabelled": [i for i in hyb[:10] if i not in g]})
        yield score

    def _query_ms(self, emb) -> float | None:
        inner = getattr(emb, "inner", None)  # skip the cache: this is a speed measurement
        if inner is None:
            return None
        texts = [q.search_text for q in self.questions if q.ranked][:6]
        times = []
        for t in texts:
            t0 = time.perf_counter()
            inner.embed_query(t)
            times.append((time.perf_counter() - t0) * 1000)
        return statistics.median(times[1:]) if len(times) > 1 else None  # the first call includes warm-up

    # ---- stage 2
    @contextmanager
    def _rerank(self, cfg: Config):
        from ai_news.rag.nodes import to_candidate
        rr = self._load_scorers(cfg)

        def score(q: Question) -> tuple[dict, dict]:
            cands = [to_candidate(self.by_id[i]) for i in q.pool]
            for c in cands:
                c["upvotes"] = 0  # judge the model alone: no popularity or recency boost, no MMR
            t0 = time.perf_counter()
            ordered = rr.rerank(q.search_text, cands).candidates
            secs = time.perf_counter() - t0
            ids = [c["id"] for c in ordered]
            return ({"ndcg10": metrics.ndcg(ids, q.grades), "precision6": metrics.precision(ids, q.grades, 6),
                     "mrr": metrics.mrr(ids, q.grades), "seconds": secs},
                    {"top": ids[:10], "scores": [[round(c["relevance"], 5), q.grades.get(c["id"], 0)] for c in ordered]})
        yield score

    # ---- stage 3
    def _grading_set(self, q: Question) -> list[str]:
        """Six items, like GRADE_TOP: up to three relevant, the rest hard negatives, in an order that gives
        nothing away."""
        rel = [i for i in q.pool if q.grades.get(i, 0) >= metrics.RELEVANT][:3]
        neg = [i for i in q.pool if q.grades.get(i, 0) == 0]
        return sorted(rel + neg[:6 - len(rel)], key=lambda i: hashlib.sha1(f"{q.id}{i}".encode()).hexdigest())

    @contextmanager
    def _generate(self, cfg: Config):
        from ai_news.observability import compute_rag_scores
        from ai_news.rag.nodes import RagNodes, format_docs_for_generate, to_candidate
        with self._llm(cfg.generate) as llm:
            nodes = RagNodes(llm, None, fast_analyze=False, grade_skip_threshold=2.0)  # 2.0 = always ask the LLM

            def score(q: Question) -> tuple[dict, dict]:
                calls: list[dict] = []

                def step(fn, state: dict) -> dict:
                    llm.calls.clear()
                    out = fn(state)
                    calls.extend(llm.take_calls())
                    return out

                text = q.search_text
                plan = step(nodes.analyze_query, {"question": q.question, "history": q.history})
                todo = [to_candidate(self.by_id[i], 1.0) for i in self._grading_set(q)]
                verdicts = step(nodes.grade_documents, {"question": text, "matches": todo})["verdicts"]
                step(nodes.rewrite_query, {"question": text, "queries": [text]})
                valid = [_json_ok(c["text"]) for c in calls]
                # An unparsable grading reply makes the app keep everything; that is not the model's verdict.
                said = {i: v["relevant"] for i, v in verdicts.items()} if valid[1] else {}

                best = sorted((i for i, g in q.grades.items() if g >= metrics.RELEVANT),
                              key=lambda i: (-q.grades[i], q.pool.index(i)))[:6]
                near = q.pool[:5] if not best else []
                state = {"question": text,
                         "relevant": [to_candidate(self.by_id[i], 1.0 - n / 100) for n, i in enumerate(best)],
                         "matches": [to_candidate(self.by_id[i], 1.0 - n / 100) for n, i in enumerate(best or near)]}
                state = {**state, **step(nodes.generate, state)}
                raw = calls[-1]["text"]  # without the note the app adds when nothing passed the relevance check
                state.update(nodes.output_guardrail(state))
                app = compute_rag_scores(state)
                s = {
                    "json_ok": statistics.fmean(valid),
                    "analyze_acc": statistics.fmean([_same_window(plan.get("days"), q.days),
                                                     plan.get("source_type") == q.source_type]) if valid[0] else 0.0,
                    "judge_acc": metrics.judge_accuracy(said, {c["id"]: q.grades.get(c["id"], 0) for c in todo}),
                    "key_points": metrics.key_point_recall(raw, q.key_points),
                    "gap_ok": float(metrics.admits_gap(raw)) if q.kind == "no_answer" else None,
                    "cite_valid": app["answer_citation_validity"][0] if best else None,
                    "grounding": app["answer_lexical_grounding"][0] if best else None,
                    "format_ok": float(metrics.is_plain_prose(raw)),
                    "cut_off": statistics.fmean([c.get("cut_off", False) for c in calls]),
                    "output_tokens": sum(c.get("output_tokens", 0) for c in calls),
                    "seconds": sum(c["seconds"] for c in calls),
                }
                s["quality"] = _weighted("generate", s)
                detail = {"answer": raw, "sources": best or near, "verdicts": said,
                          "replies": [c["text"][:600] for c in calls[:-1]]}
                if cfg.judge:
                    docs = format_docs_for_generate([to_candidate(self.by_id[i]) for i in best or near])
                    s["judge_faithful"], detail["judge"] = self._judge(cfg.judge, docs, raw)
                return s, detail
            yield score

    def _judge(self, model: str, docs: str, answer: str) -> tuple[float | None, str]:
        from ai_news.rag.nodes import extract_json
        from langchain_core.messages import HumanMessage
        judge = self._chat(model) if self._chat else OllamaChat(self.ollama, model, max_new_tokens=150)
        text = judge.invoke([HumanMessage(content=JUDGE_PROMPT.format(docs=docs, answer=answer))]).content
        try:
            d = extract_json(text)
            return min(max((float(d["score"]) - 1) / 4, 0.0), 1.0), str(d.get("reason", ""))
        except (ValueError, KeyError, TypeError):
            return None, f"unusable judge reply: {text[:200]}"

    # ---- stage 4
    @contextmanager
    def _e2e(self, cfg: Config):
        from ai_news.observability import compute_rag_scores
        from ai_news.rag.graph import build_graph
        from ai_news.rag.nodes import RagNodes
        store = golden.build_store(self._embeddings(self._spec("embed", cfg.embed)), self.items)
        rr = self._load_scorers(cfg)
        with self._llm(cfg.generate) as llm, _min_relevance(cfg.min_relevance):
            # Same settings as app.py. Live arXiv is a stub that finds nothing, so runs are repeatable.
            graph = build_graph(RagNodes(llm, store, rr, live_search=lambda q: [], max_query_chars=200,
                                         max_retrieved=cfg.cap, fast_analyze=True, grade_top=6,
                                         grade_skip_threshold=cfg.grade_skip))

            def score(q: Question) -> tuple[dict, dict]:
                llm.calls.clear()
                t0 = time.perf_counter()
                out = graph.invoke({"question": q.question, "history": q.history, "filters": {}})
                secs = time.perf_counter() - t0
                calls = llm.take_calls()
                refs = [r["id"] for r in out.get("references") or []]
                blocked = bool(out.get("guardrail_blocked"))
                app = compute_rag_scores(out)
                raw = calls[-1]["text"] if calls else ""
                s = {
                    "ndcg10": metrics.ndcg(refs, q.grades) if q.ranked else None,
                    "key_points": metrics.key_point_recall(raw, q.key_points),
                    "cite_valid": app.get("answer_citation_validity", (None,))[0] if q.ranked else None,
                    "gap_ok": float(metrics.admits_gap(raw)) if q.kind == "no_answer" else None,
                    "blocked_ok": float(blocked is (q.kind == "blocked")) if blocked or q.kind == "blocked" else None,
                    "llm_calls": len(calls), "rewrites": out.get("retries", 0),
                    "live_searches": float(bool(out.get("live_searched"))), "seconds": secs,
                }
                s["quality"] = _weighted("e2e", s)
                return s, {"answer": out.get("answer", ""), "top": refs, "trace": out.get("trace", [])}
            yield score


def _same_window(got: int | None, want: int | None) -> bool:
    return got is None if want is None else got is not None and abs(got - want) <= max(1, want * 0.15)


# ------------------------------------------------------------------ reading results
def leaderboard(results: Results, stage: str, questions: list[Question]) -> list[dict]:
    """One entry per config, best first, each compared with the Space's current setup on the same questions."""
    rows = results.of(stage, {q.id for q in questions})
    key = PRIMARY[stage]
    base_label = space_config(stage).label

    def by_q(label: str) -> dict[str, float]:
        return {qid: r["metrics"][key] for qid, r in rows.get(label, {}).items() if key in r["metrics"]}

    out = []
    for label, qrows in rows.items():
        scores = by_q(label)
        if not scores:
            continue
        means = {}
        for m in dict.fromkeys(k for r in qrows.values() for k in r["metrics"]):
            vals = [r["metrics"][m] for r in qrows.values() if m in r["metrics"]]
            means[m] = statistics.median(vals) if m == "seconds" else statistics.fmean(vals)
        entry = {"label": label, "baseline": label == base_label, "n": len(scores), "score": means[key],
                 "metrics": means, "config": next(iter(qrows.values()))["config"], "diff": None}
        if not entry["baseline"]:
            entry["diff"] = metrics.bootstrap_diff(scores, by_q(base_label))
        entry["verdict"] = _verdict(entry)
        out.append(entry)
    return sorted(out, key=lambda e: -e["score"])


def _verdict(e: dict) -> str:
    if e["baseline"]:
        return "current setup"
    if not e["diff"]:
        return "run the current setup to compare"
    _, lo, hi, _ = e["diff"]
    return "better" if lo > 0 else "worse" if hi < 0 else "no clear difference"


def cutoff(value: float) -> str:
    """A threshold as text, rounded down: rounding 0.9987 up to 1.00 would give a cut-off nothing can reach."""
    return f"{math.floor(value * 1e4) / 1e4:.4f}"


def reranker_thresholds(results: Results, label: str, questions: list[Question]) -> dict | None:
    """MIN_RELEVANCE and GRADE_SKIP_THRESHOLD tuned on the dev questions and checked on the test ones."""
    rows = results.of("rerank").get(label, {})
    pairs = {s: [tuple(p) for q in questions if q.split == s and q.id in rows for p in rows[q.id]["detail"]["scores"]]
             for s in ("dev", "test")}
    if not pairs["dev"] or not pairs["test"]:
        return None
    cuts = metrics.calibrate(pairs["dev"])
    out: dict = dict(cuts)
    if cuts["min_relevance"] is not None:
        out["keeps"] = metrics.threshold_quality(pairs["test"], cuts["min_relevance"])[0]
    if cuts["grade_skip"] is not None:
        out["skip_precision"] = metrics.threshold_quality(pairs["test"], cuts["grade_skip"])[1]
    return out


def _params(cfg: dict) -> float | None:
    """Total size of a config's models, or None if any is unknown."""
    known = {(m.step, m.id): m.params_m for s in ("embed", "rerank", "generate") for m in shortlist(s)}
    sizes = [known.get(m) for m in Config(**cfg).models()]
    return sum(sizes) if sizes and None not in sizes else None  # type: ignore[arg-type]


def pick(board: list[dict]) -> tuple[dict | None, str]:
    """The config worth switching to, and why. Prefers a clear win, then a smaller model that loses nothing much."""
    base = next((e for e in board if e["baseline"]), None)
    if not base:
        return None, "Run the current setup too, so there is something to compare with."
    others = [e for e in board if e["diff"]]
    if not others:
        return base, "the only one with enough results so far"
    if wins := [e for e in others if e["diff"][1] > 0]:
        return wins[0], "clearly better than the current setup"
    size = _params(base["config"])
    small = [e for e in others if e["diff"][1] > -MARGIN and size and (_params(e["config"]) or size) < size]
    if small:
        return small[0], f"smaller, and at most {MARGIN:g} worse even in the unlucky case"
    return base, "nothing tested is clearly better, or as good and smaller"


def recommend(results: Results, questions: list[Question]) -> list[str]:
    """Plain-text advice: the best choice per step and the settings that go with it."""
    out = []
    env: list[str] = []
    for stage in ("retrieve", "rerank", "generate"):
        board = leaderboard(results, stage, questions)
        if not board:
            out.append(f"{STAGE_NAMES[stage]}: no results yet.")
            continue
        best, why = pick(board)
        if not best:
            out.append(f"{STAGE_NAMES[stage]}: {why}")
            continue
        out.append(f"{STAGE_NAMES[stage]}: {best['label']} ({why}; {best['n']} questions)")
        if best["baseline"]:
            continue
        cfg = Config(**best["config"])
        if stage == "retrieve":
            env.append(f"EMBED_MODEL_ID={cfg.embed}")
            out.append("   Warning: the whole corpus must be re-embedded with this model first, and the GitHub refresh job "
                       "needs the same setting. The app doesn't check that a saved index matches the model.")
            spec = next((m for m in shortlist("embed") if m.id == cfg.embed), None)
            if spec and (spec.doc_prompt or spec.query_prompt) and "bge-" not in cfg.embed:
                out.append("   Warning: this model needs text prompts that ai_news/llm.py load_embeddings only adds for BGE.")
        elif stage == "rerank":
            env += [f"RERANK_MODEL_ID={cfg.rerank}", f"RERANK_STAGE2_MODEL_ID={cfg.rerank2 or 'none'}"]
            if t := reranker_thresholds(results, best["label"], questions):
                if t["grade_skip"] is not None:
                    env.append(f"GRADE_SKIP_THRESHOLD={cutoff(t['grade_skip'])}")
                if t["min_relevance"] is not None:
                    out.append(f"   Also set MIN_RELEVANCE to about {cutoff(t['min_relevance'])} in ai_news/rag/nodes.py; "
                               "the current value was tuned for the BGE rerankers.")
        else:
            env.append(f"LLM_MODEL_ID={cfg.generate}")
            if "thinking" in next((m.note.lower() for m in shortlist("generate") if m.id == cfg.generate), ""):
                out.append("   Warning: this is a thinking model. The app must turn thinking off, or its hidden reasoning "
                           "uses up the token limits.")
    if env:
        out += ["", "Settings to try end to end, then on the Space:"] + [f"  {e}" for e in env]
    if len([q for q in questions if q.ranked]) < 20:
        out += ["", "These are quick-run results. Do the full run before deciding."]
    return out


def with_models(cfg: Config, **models) -> Config:
    return replace(cfg, **{k: v for k, v in models.items() if v})
