"""The bench as a local web page. Same runner and leaderboard as run.py; it only listens on this machine."""

from __future__ import annotations

import time

import gradio as gr

from bench import golden, registry, stages
from bench.backends import BackendError, Ollama
from bench.run import fmt, model_table, pulled_or_none

STEP_CHOICES = [(registry.STEP_NAMES[s], s) for s in registry.STEPS]
STAGE_CHOICES = [(stages.STAGE_NAMES[s], s) for s in stages.STAGES]
STEP_OF = {"retrieve": "embed", "rerank": "rerank", "generate": "generate"}
NO_SECOND = "(none)"


# ------------------------------------------------------------------ Models tab
def _frame(specs: list[registry.ModelSpec]) -> dict:
    head, rows = model_table(specs, pulled_or_none(Ollama()))
    return {"headers": head, "data": rows}


def show_models(step: str):
    specs = registry.shortlist(step)
    notes = "\n".join(f"- **{m.id}**: {m.note}" for m in specs if m.note)
    return _frame(specs), notes


def discover(step: str, search: str, max_params: float | None, sort: str):
    try:
        specs = registry.discover(step, search or "", max_params or None, sort=sort)
    except Exception as e:
        raise gr.Error(f"The Hugging Face search failed: {type(e).__name__}: {e}"[:300])
    note = f"{len(specs)} models." if specs else "Nothing matched. Try fewer words or a larger size limit."
    return gr.update(value=_frame(specs), visible=bool(specs)), note + " Paste a model name into **Run** to test it."


def pull(name: str):
    if not (name or "").strip():
        yield "Pick or type a model first."
        return
    last = 0.0
    try:
        for line in Ollama().pull(name.strip()):
            if time.time() - last > 0.5:
                last = time.time()
                yield f"{name}: {line}"
        yield f"{name} is ready."
    except BackendError as e:
        yield str(e)


# ------------------------------------------------------------------ Run tab
def model_choices(step: str) -> list[str]:
    return [m.id for m in registry.shortlist(step)]


def stage_changed(stage: str):
    e2e = stage == "e2e"
    choices = [] if e2e else model_choices(STEP_OF[stage])
    return (gr.update(visible=not e2e, choices=choices, value=[]), gr.update(visible=e2e),
            gr.update(visible=stage == "generate"))


def build_configs(stage: str, models: list[str], judge: str, embed: str, rerank: str, rerank2: str, generate: str,
                  cap: float, min_rel: float | None, skip: float) -> list[stages.Config]:
    base = stages.space_config(stage)
    if stage == "e2e":
        cand = stages.Config("e2e", embed=embed.strip(), rerank=rerank.strip(),
                             rerank2="" if rerank2 == NO_SECOND else rerank2.strip(), generate=generate.strip(),
                             cap=int(cap), min_relevance=min_rel or None, grade_skip=float(skip))
        return [base] if cand == base else [base, cand]
    cfgs = [stages.make_config(stage, m) for m in models] if models else stages.shortlist_configs(stage)
    if base not in cfgs:
        cfgs = [base] + cfgs
    if stage == "generate" and (judge or "").strip():
        cfgs = [stages.replace(c, judge=judge.strip()) for c in cfgs]
    return cfgs


def run(stage: str, models: list[str], quick: bool, force: bool, *parts):
    questions = golden.load_questions(quick=quick)
    bench = stages.Bench(questions)
    log: list[str] = []
    cfgs = build_configs(stage, models or [], *parts)
    status = "Starting…"
    yield status, "", gr.update(interactive=False)
    t0, last = time.time(), 0.0
    for ev in bench.run(cfgs, force=force):
        cfg, k = ev["config"], cfgs.index(ev["config"]) + 1
        where = f"Model {k} of {len(cfgs)}: **{cfg.label}**"
        if ev["event"] == "start":
            kept = ev["total"] - ev["todo"]
            log.append(f"{cfg.label}: {ev['todo']} questions" + (f" ({kept} already done)" if kept else ""))
            status = f"{where}, loading"
        elif ev["event"] == "row":
            status = f"{where}, question {ev['n']} of {ev['todo']} ({time.time() - t0:.0f}s)"
            if time.time() - last < 0.3 and ev["n"] != ev["todo"]:
                continue
            last = time.time()
        elif ev["event"] == "error":
            log.append(f"   failed{' ' + ev['qid'] if ev['qid'] else ''}: {ev['message']}")
        yield status, "\n".join(log), gr.update()
    bad = sum("failed" in line for line in log)
    yield (f"Finished in {time.time() - t0:.0f}s" + (f" with {bad} failures (see the log)." if bad else ".")
           + " Open **Results** to compare."), "\n".join(log), gr.update(interactive=True)


# ------------------------------------------------------------------ Results tab
def show_results(stage: str, quick: bool):
    questions = golden.load_questions(quick=quick)
    results = stages.Results()
    board = stages.leaderboard(results, stage, questions)
    cols = [c for c in stages.COLUMNS[stage] if any(c in e["metrics"] for e in board)]
    head = ["Model", "Verdict", cols[0], "Change", "95% interval", *cols[1:], "n"] if cols else []
    rows = [[e["label"], e["verdict"], fmt(e["score"]), f"{e['diff'][0]:+.3f}" if e["diff"] else "",
             f"{e['diff'][1]:+.3f} to {e['diff'][2]:+.3f}" if e["diff"] else "",
             *[fmt(e["metrics"].get(c), c) for c in cols[1:]], e["n"]] for e in board]
    extra = ""
    if stage == "rerank" and board:
        lines = []
        for e in board:
            if t := stages.reranker_thresholds(results, e["label"], questions):
                keep = stages.cutoff(t["min_relevance"]) if t["min_relevance"] is not None else "–"
                skip = stages.cutoff(t["grade_skip"]) if t["grade_skip"] is not None else "none is safe"
                lines.append(f"| {e['label']} | {keep} | {skip} |")
        if lines:
            extra = ("**Suggested thresholds** (each reranker scores on its own scale)\n\n"
                     "| Model | MIN_RELEVANCE | GRADE_SKIP_THRESHOLD |\n|---|---|---|\n" + "\n".join(lines))
    elif stage in ("generate", "e2e") and board:
        extra = ("Ollama's default models are compressed to 4 bits; the Space runs full weights, so expect small "
                 "differences there.")
    labels = [e["label"] for e in board]
    empty = "" if board else "No results for this stage yet. Start one in **Run**."
    return (gr.update(value={"headers": head, "data": rows}, visible=bool(board)), empty + extra,
            "\n".join(stages.recommend(results, questions)),
            gr.update(choices=labels, value=labels[0] if labels else None))


def show_detail(stage: str, label: str | None, qid: str | None) -> str:
    if not label or not qid:
        return ""
    q = next(q for q in golden.load_questions() if q.id == qid)
    row = stages.Results().of(stage).get(label, {}).get(qid)
    if not row:
        return "This model has no result for that question."
    titles = {i.id: i.title for i in golden.load_corpus()}
    d = row["detail"]
    out = [f"### {q.question}"]
    if q.history:
        out.append("Earlier in the chat: " + "; ".join(f"_{h}_" for h in q.history))
    out.append("**Scores:** " + ", ".join(f"{k} {fmt(v, k)}" for k, v in row["metrics"].items()))
    if d.get("answer"):
        out.append("**Answer**\n\n" + d["answer"])
    if q.key_points and d.get("answer"):
        from bench.metrics import matches_any
        out.append("**Expected points**\n" + "\n".join(
            f"- {'✓' if matches_any(d['answer'], kp['any']) else '✗'} {kp['name']}" for kp in q.key_points))
    if d.get("judge"):
        out.append(f"**Judge:** {d['judge']}")
    ids = d.get("top") or d.get("sources") or []
    if ids:
        out.append("**Items, in order** (label: 3 exact, 2 relevant, 1 loosely related, 0 off-topic)\n\n" + "\n".join(
            f"{n}. [{q.grades.get(i, 'unlabelled')}] {titles.get(i, i)}" for n, i in enumerate(ids, 1)))
    if d.get("trace"):
        out.append("**Steps**\n" + "\n".join(f"- {t}" for t in d["trace"]))
    return "\n\n".join(out)


# ------------------------------------------------------------------ Golden set tab
def golden_rows() -> list[list]:
    return [[q.id, q.question, q.kind, q.split, "yes" if q.quick else "",
             sum(g >= 2 for g in q.grades.values()), len(q.key_points)] for q in golden.load_questions()]


def golden_detail(qid: str | None) -> str:
    if not qid:
        return ""
    q = next(q for q in golden.load_questions() if q.id == qid)
    items = {i.id: i for i in golden.load_corpus()}
    out = [f"### {q.question}"]
    if q.standalone:
        out.append(f"Earlier: {'; '.join(q.history)}. Written out in full: _{q.standalone}_")
    if q.key_points:
        out.append("**A good answer mentions:** " + ", ".join(kp["name"] for kp in q.key_points))
    ranked = sorted(q.pool, key=lambda i: -q.grades.get(i, 0))
    if ranked:
        out.append("| Label | Item |\n|---|---|\n" + "\n".join(
            f"| {q.grades.get(i, 0)} | [{items[i].title.replace('|', '/')}]({items[i].url}) |" for i in ranked))
    return "\n\n".join(out)


def build() -> gr.Blocks:
    all_q = [(f"{q.id}: {q.question[:90]}", q.id) for q in golden.load_questions()]
    e2e = stages.space_config("e2e")
    with gr.Blocks(title="Model bench") as demo:
        gr.Markdown("# Model bench\nCompare Hugging Face models for each step of the pipeline, on this machine. "
                    "Nothing here is part of the Space.")
        with gr.Tab("Models"):
            step = gr.Radio(STEP_CHOICES, value="embed", label="Step")
            gr.Markdown("### Shortlist")
            short = gr.Dataframe(interactive=False, wrap=True)
            notes = gr.Markdown()
            gr.Markdown("### Find more on Hugging Face")
            with gr.Row():
                search = gr.Textbox(label="Words in the name (optional)")
                size = gr.Number(label="Largest size, in millions of parameters (optional)", value=None)
                sort = gr.Dropdown([("Trending", "trendingScore"), ("Most downloaded", "downloads"),
                                    ("Most liked", "likes"), ("Newest", "lastModified")], value="trendingScore",
                                   label="Order")
            find = gr.Button("Search Hugging Face")
            found_note = gr.Markdown()
            found = gr.Dataframe(interactive=False, wrap=True, visible=False)
            gr.Markdown("### Download an answer model with Ollama")
            with gr.Row():
                pull_name = gr.Dropdown([m.ollama for m in registry.shortlist("generate")], label="Ollama name",
                                        allow_custom_value=True, value=None)
                pull_btn = gr.Button("Download")
            pull_note = gr.Markdown()
            gr.on([demo.load, step.change], show_models, step, [short, notes])
            find.click(discover, [step, search, size, sort], [found, found_note])
            pull_btn.click(pull, pull_name, pull_note)

        with gr.Tab("Run"):
            stage = gr.Radio(STAGE_CHOICES, value="retrieve", label="Stage")
            models = gr.Dropdown(model_choices("embed"), value=[], multiselect=True, allow_custom_value=True,
                                 label="Models to test", info="Leave empty for the whole shortlist, or type any Hugging "
                                 "Face model id. Chain two rerankers as first+second. The Space's current setup is always included.")
            with gr.Group(visible=False) as combo:
                with gr.Row():
                    c_embed = gr.Dropdown(model_choices("embed"), value=e2e.embed, allow_custom_value=True, label="Retrieval")
                    c_gen = gr.Dropdown(model_choices("generate"), value=e2e.generate, allow_custom_value=True,
                                        label="Answer generation")
                with gr.Row():
                    c_rr = gr.Dropdown(model_choices("rerank"), value=e2e.rerank, allow_custom_value=True, label="Reranker")
                    c_rr2 = gr.Dropdown([NO_SECOND, *model_choices("rerank")], value=e2e.rerank2, allow_custom_value=True,
                                        label="Second reranker")
                with gr.Row():
                    c_cap = gr.Slider(5, 100, value=10, step=5, label="Posts passed to the reranker")
                    c_min = gr.Number(value=None, label="MIN_RELEVANCE (empty = the app's value)")
                    c_skip = gr.Number(value=0.75, minimum=0, maximum=1, step=0.0001, label="GRADE_SKIP_THRESHOLD")
            judge = gr.Textbox(label="Judge model (optional)", visible=False,
                               info="An Ollama model that also rates how faithful each answer is. Slower; use a different "
                                    "model from the ones tested.")
            with gr.Row():
                quick = gr.Checkbox(value=True, label="Quick: about 10 questions")
                force = gr.Checkbox(value=False, label="Run again even if results exist")
            with gr.Row():
                go = gr.Button("Run", variant="primary")
                stop = gr.Button("Stop")
            status = gr.Markdown()
            log = gr.Textbox(label="Log", lines=10, interactive=False)
            stage.change(stage_changed, stage, [models, combo, judge])
            job = go.click(run, [stage, models, quick, force, judge, c_embed, c_rr, c_rr2, c_gen, c_cap, c_min, c_skip],
                           [status, log, go], concurrency_limit=1)
            stop.click(lambda: ("Stopped. Finished questions are saved; run again to continue.", gr.update(interactive=True)),
                       None, [status, go], cancels=job)

        with gr.Tab("Results") as results_tab:
            with gr.Row():
                r_stage = gr.Radio(STAGE_CHOICES, value="retrieve", label="Stage")
                r_quick = gr.Checkbox(value=False, label="Only the quick questions")
            board = gr.Dataframe(interactive=False, wrap=True)
            r_note = gr.Markdown()
            advice = gr.Textbox(label="Recommendation", lines=3, max_lines=25, interactive=False)
            gr.Markdown("### Look at one question")
            with gr.Row():
                d_model = gr.Dropdown([], label="Model")
                d_q = gr.Dropdown(all_q, value=all_q[0][1] if all_q else None, label="Question")
            detail = gr.Markdown()
            gr.on([results_tab.select, r_stage.change, r_quick.change], show_results, [r_stage, r_quick],
                  [board, r_note, advice, d_model])
            gr.on([d_model.change, d_q.change], show_detail, [r_stage, d_model, d_q], detail)

        with gr.Tab("Golden set"):
            gr.Markdown("The questions every model is tested on. Labels live in `tests/bench/golden/questions.jsonl`; "
                        "after editing them, run `python tests/bench/run.py check`.")
            gr.Dataframe(value=golden_rows, headers=["Id", "Question", "Kind", "Split", "Quick", "Relevant items", "Key points"],
                         interactive=False, wrap=True)
            g_q = gr.Dropdown(all_q, value=all_q[0][1] if all_q else None, label="Question")
            g_detail = gr.Markdown(value=golden_detail(all_q[0][1]) if all_q else "")
            g_q.change(golden_detail, g_q, g_detail)
    return demo
