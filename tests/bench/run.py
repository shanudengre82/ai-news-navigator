"""Compare Hugging Face models for each pipeline step on this machine. See tests/bench/README.md.

    python tests/bench/run.py check                          # is everything set up?
    python tests/bench/run.py models                         # shortlist per step
    python tests/bench/run.py discover --step rerank         # search the Hugging Face Hub
    python tests/bench/run.py run --stage rerank --quick     # test the whole shortlist on 10 questions
    python tests/bench/run.py run --stage generate --models Qwen/Qwen3.5-4B granite4.2:3b
    python tests/bench/run.py compare                        # leaderboards and recommendation
    python tests/bench/run.py ui                             # the same in the browser
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from bench import golden, registry, stages  # noqa: E402
from bench.backends import BackendError, Ollama, device, is_pulled  # noqa: E402


def table(head: list[str], rows: list[list]) -> str:
    cells = [head] + [["" if c is None else str(c) for c in r] for r in rows]
    width = [max(len(r[i]) for r in cells) for i in range(len(head))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, width)).rstrip() for r in cells]
    return "\n".join([lines[0], "  ".join("-" * w for w in width), *lines[1:]])


def fmt(v: float | None, name: str = "") -> str:
    if v is None:
        return "-"
    return f"{v:.0f}" if name in ("query_ms", "docs_per_s", "output_tokens") else f"{v:.1f}" if name in (
        "seconds", "llm_calls") else f"{v:.3f}"


def model_rows(specs: list[registry.ModelSpec], pulled: dict[str, int] | None) -> list[list]:
    out = []
    for m in specs:
        state = ""
        if m.remote_code:
            state = "can't run (remote code)"
        elif m.step == "generate" and m.ollama:
            state = ("Ollama not running" if pulled is None else "ready" if is_pulled(m.ollama, pulled)
                     else f"ollama pull {m.ollama}")
        elif m.gated:
            state = "accept terms on the Hub"
        out.append([m.id, f"{m.params_m:,.0f}M" if m.params_m else "?", f"{m.space_gb:g} GB" if m.space_gb else "?",
                    m.license, {"space": "Space today", "local": "local default"}.get(m.baseline or "", ""),
                    m.published, f"{m.downloads:,}" if m.downloads else "", state])
    return out


MODEL_HEAD = ["Model", "Size", "Space GPU", "Licence", "In use", "Public score", "Downloads", "Status here"]


def model_table(specs: list[registry.ModelSpec], pulled: dict[str, int] | None) -> tuple[list[str], list[list]]:
    """Headers and rows, without the columns that would be empty."""
    rows = model_rows(specs, pulled)
    keep = [i for i in range(len(MODEL_HEAD)) if i == 0 or any(r[i] for r in rows)]
    return [MODEL_HEAD[i] for i in keep], [[r[i] for i in keep] for r in rows]


def pulled_or_none(client: Ollama) -> dict[str, int] | None:
    try:
        return client.pulled()
    except BackendError:
        return None


def cmd_check(_args) -> int:
    ok = True
    problems = golden.validate(golden.load_corpus(), golden.load_questions())
    print(f"Golden set    {len(golden.load_corpus())} items, {len(golden.load_questions())} questions: "
          + ("ok" if not problems else f"{len(problems)} problems"))
    for p in problems:
        print("  -", p)
    ok &= not problems
    import torch
    gpu = torch.cuda.get_device_properties(0) if device() == "cuda" else None
    print("Embedders and rerankers run on",
          f"{gpu.name} ({gpu.total_memory / 1e9:.0f} GB)" if gpu else f"CPU ({os.cpu_count()} threads)")
    client = Ollama()
    try:
        print(f"Ollama        {client.version()} at {client.url}")
        pulled = client.pulled()
        for m in registry.shortlist("generate"):
            print(f"  {'ready  ' if is_pulled(m.ollama, pulled) else 'missing'} {m.ollama:18} {m.id}")
        missing = [m.ollama for m in registry.shortlist("generate") if not is_pulled(m.ollama, pulled)]
        if missing:
            print("Download the ones you want, for example:  ollama pull", missing[0])
    except BackendError as e:
        print(f"Ollama        {e}\n  (Only the generate and e2e stages need it.)")
        ok = False
    print(f"Results go to {stages.out_dir()}")
    return 0 if ok else 1


def cmd_models(args) -> int:
    pulled = pulled_or_none(Ollama())
    for step in [args.step] if args.step else registry.STEPS:
        print(f"\n{registry.STEP_NAMES[step]}")
        print(table(*model_table(registry.shortlist(step), pulled)))
        for m in registry.shortlist(step):
            if m.note:
                print(f"  {m.id}: {m.note}")
    return 0


def cmd_discover(args) -> int:
    specs = registry.discover(args.step, args.search, args.max_params, args.limit, args.sort)
    print(f"{registry.STEP_NAMES[args.step]}: Hugging Face models up to "
          f"{args.max_params or registry.DEFAULT_MAX_PARAMS_M[args.step]:,.0f}M parameters\n")
    print(table(*model_table(specs, pulled_or_none(Ollama()))))
    print(f"\nTry one:  python tests/bench/run.py run --stage {dict(embed='retrieve').get(args.step, args.step)} "
          "--models <model id>")
    return 0


def configs_from_args(args, stage: str) -> list[stages.Config]:
    base = stages.space_config(stage)
    if stage == "e2e":
        cand = stages.with_models(base, embed=args.embed, rerank=args.rerank, generate=args.generate)
        if args.rerank:
            first, _, second = (p.strip() for p in args.rerank.partition("+"))
            cand = stages.replace(cand, rerank=first, rerank2=second)
        cand = stages.replace(cand, cap=args.cap, min_relevance=args.min_relevance, grade_skip=args.grade_skip,
                              judge="")
        return [base] if cand == base else [base, cand]
    if not args.models:
        cfgs = stages.shortlist_configs(stage)
    else:
        cfgs = [stages.make_config(stage, m) for m in args.models]
        if base not in cfgs and not args.no_baseline:
            cfgs = [base] + cfgs
    if stage == "generate" and args.judge:
        cfgs = [stages.replace(c, judge=args.judge) for c in cfgs]
    return cfgs


def cmd_run(args) -> int:
    questions = golden.load_questions(quick=args.quick)
    if problems := golden.validate(golden.load_corpus(), golden.load_questions()):
        print("The golden set has problems; fix them first (run: check).\n  - " + "\n  - ".join(problems[:5]))
        return 1
    bench = stages.Bench(questions)
    if args.stage == "all" and args.models:
        print("--models needs a single --stage")
        return 2
    failed = False
    for stage in stages.STAGES if args.stage == "all" else [args.stage]:
        print(f"\n=== {stages.STAGE_NAMES[stage]} ({len(bench.applicable(stage))} questions)")
        for ev in bench.run(configs_from_args(args, stage), force=args.force):
            cfg, kind = ev["config"], ev["event"]
            if kind == "start":
                t0 = time.time()
                kept = ev["total"] - ev["todo"]
                print(f"{cfg.label}: {ev['todo']} to run" + (f", {kept} already done" if kept else ""), flush=True)
            elif kind == "row" and (ev["n"] % 10 == 0 or stage in ("generate", "e2e")):
                m = ev["row"]["metrics"]
                print(f"  {ev['n']}/{ev['todo']} {ev['qid']}  {stages.PRIMARY[stage]} "
                      f"{fmt(m.get(stages.PRIMARY[stage]))}  ({time.time() - t0:.0f}s)", flush=True)
            elif kind == "error":
                failed = True
                print(f"  failed{' ' + ev['qid'] if ev['qid'] else ''}: {ev['message']}", flush=True)
    print_boards(bench.results, questions, None if args.stage == "all" else args.stage)
    return 1 if failed else 0


def print_boards(results: stages.Results, questions: list, stage: str | None) -> None:
    for st in [stage] if stage else stages.STAGES:
        board = stages.leaderboard(results, st, questions)
        if not board:
            continue
        cols = [c for c in stages.COLUMNS[st] if any(c in e["metrics"] for e in board)]
        print(f"\n{stages.STAGE_NAMES[st]}")
        print(table(["Model", "n", "vs current (95% interval)", "Verdict", *cols],
                    [[e["label"], e["n"], "{:+.3f} ({:+.3f} to {:+.3f})".format(*e["diff"][:3]) if e["diff"] else "",
                      e["verdict"], *[fmt(e["metrics"].get(c), c) for c in cols]] for e in board]))
        if st == "rerank":
            print("\n  Thresholds, tuned on dev questions and checked on test questions:")
            for e in board:
                if t := stages.reranker_thresholds(results, e["label"], questions):
                    skip = (f"GRADE_SKIP_THRESHOLD {stages.cutoff(t['grade_skip'])} ({t['skip_precision']:.0%} of skipped items relevant)"
                            if t["grade_skip"] is not None else "no safe GRADE_SKIP_THRESHOLD")
                    keep = (f"MIN_RELEVANCE {stages.cutoff(t['min_relevance'])} (keeps {t['keeps']:.0%} of relevant items)"
                            if t["min_relevance"] is not None else "")
                    print(f"  {e['label']}: {keep}; {skip}")
        if st in ("generate", "e2e"):
            print("  Ollama's default models are compressed to 4 bits; the Space runs full weights, so expect "
                  "small differences there.")


def cmd_compare(args) -> int:
    questions = golden.load_questions(quick=args.quick)
    results = stages.Results()
    print_boards(results, questions, args.stage)
    print("\nRecommendation\n" + "\n".join(stages.recommend(results, questions)))
    return 0


def cmd_ui(args) -> int:
    from bench.ui import build
    build().queue(default_concurrency_limit=4).launch(server_name="127.0.0.1", server_port=args.port,
                                                      inbrowser=not args.no_browser, share=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):  # model ids and answers may hold characters Windows consoles can't encode
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.ERROR)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="check the golden set, device and Ollama").set_defaults(fn=cmd_check)
    s = sub.add_parser("models", help="show the shortlist")
    s.add_argument("--step", choices=registry.STEPS)
    s.set_defaults(fn=cmd_models)
    s = sub.add_parser("discover", help="search the Hugging Face Hub for candidates")
    s.add_argument("--step", choices=registry.STEPS, required=True)
    s.add_argument("--search", default="", help="words in the model name")
    s.add_argument("--max-params", type=float, help="size limit in millions of parameters")
    s.add_argument("--sort", default="trendingScore", choices=["trendingScore", "downloads", "likes", "lastModified"])
    s.add_argument("--limit", type=int, default=20)
    s.set_defaults(fn=cmd_discover)
    s = sub.add_parser("run", help="run a stage")
    s.add_argument("--stage", choices=[*stages.STAGES, "all"], required=True)
    s.add_argument("--models", nargs="+", help='model ids (default: the shortlist); chain rerankers as "a+b"')
    s.add_argument("--quick", action="store_true", help="about 10 questions instead of all")
    s.add_argument("--force", action="store_true", help="rerun questions that already have results")
    s.add_argument("--no-baseline", action="store_true", help="don't add the Space's current model")
    s.add_argument("--judge", default="", help="Ollama model that also rates answers (generate stage)")
    e2e = s.add_argument_group("end to end (e2e): change one or more parts of the current setup")
    e2e.add_argument("--embed")
    e2e.add_argument("--rerank", help='one reranker, or "first+second"')
    e2e.add_argument("--generate")
    e2e.add_argument("--cap", type=int, default=10, help="posts passed from search to the reranker (default 10)")
    e2e.add_argument("--min-relevance", type=float)
    e2e.add_argument("--grade-skip", type=float, default=0.75)
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("compare", help="leaderboards and recommendation")
    s.add_argument("--stage", choices=stages.STAGES)
    s.add_argument("--quick", action="store_true", help="only the --quick questions")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("ui", help="open the local web page")
    s.add_argument("--port", type=int, default=7861)
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(fn=cmd_ui)
    args = p.parse_args(argv)
    try:
        return args.fn(args)
    except BackendError as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
