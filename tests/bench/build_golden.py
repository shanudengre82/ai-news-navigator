"""Grow the golden set from the real corpus. Needs a local copy of the corpus in ./data (or DATA_DIR).

    python tests/bench/build_golden.py suggest "speculative decoding on phones" --type paper
    python tests/bench/build_golden.py add 1a2b3c4d5e6f7a8b 9a8b7c6d5e4f3a2b

`suggest` lists likely matches with their ids. `add` copies items into golden/corpus.jsonl. Then add the question and
its labels to golden/questions.jsonl by hand and run `python tests/bench/run.py check`. Any change to these files
starts a fresh set of results.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench import golden  # noqa: E402

BLOG_CHARS = 200  # blog text belongs to its publisher, so only a short excerpt is kept
CORPUS = golden.GOLDEN_DIR / "corpus.jsonl"


def to_row(item, newest: datetime) -> dict:
    """An item as stored in corpus.jsonl: its age instead of its date, no author names, blog text shortened."""
    from ai_news.fetchers.common import parse_iso
    text = item.summary
    if item.source_type == "blog" and len(text) > BLOG_CHARS:
        text = text[:BLOG_CHARS].rsplit(" ", 1)[0] + "…"
    age = (newest - parse_iso(item.published)).total_seconds() / 86400
    return {"title": item.title, "url": item.url, "source": item.source, "source_type": item.source_type,
            "summary": text, "upvotes": item.upvotes, "age_days": round(age, 2)}


def full_store():
    from ai_news.config import settings
    from ai_news.llm import load_embeddings
    from ai_news.store import CorpusStore
    store = CorpusStore(settings.data_dir, load_embeddings(settings.embed_model_id), dataset_repo=settings.dataset_repo)
    store.pull()
    store.load()
    if not store.items:
        raise SystemExit(f"No corpus in {settings.data_dir}. Set DATASET_REPO to download yours, or run scripts/build_corpus.py.")
    return store


def suggest(store, question: str, days: int | None = None, source_type: str | None = None, k: int = 20) -> list:
    """Best matches by the app's own hybrid search."""
    from ai_news.rag.nodes import RagNodes
    found = RagNodes(None, store, max_retrieved=k).retrieve(
        {"question": question, "queries": [question], "days": days, "source_type": source_type})
    return [store.items[c["id"]] for c in found["candidates"]]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("suggest")
    s.add_argument("question")
    s.add_argument("--days", type=int)
    s.add_argument("--type", choices=["paper", "blog"])
    s.add_argument("-k", type=int, default=20)
    a = sub.add_parser("add")
    a.add_argument("ids", nargs="+")
    args = p.parse_args()

    store = full_store()
    have = {i.id for i in golden.load_corpus()}
    if args.cmd == "suggest":
        for it in suggest(store, args.question, args.days, args.type, args.k):
            print(f"{it.id} {'(in golden set) ' if it.id in have else ''}{it.title}\n    {it.summary[:160]}")
        return 0
    if unknown := [i for i in args.ids if i not in store.items]:
        print("Not in the corpus:", ", ".join(unknown))
        return 1
    from ai_news.fetchers.common import parse_iso
    newest = max(parse_iso(i.published) for i in store.items.values())
    new = [i for i in dict.fromkeys(args.ids) if i not in have]
    with CORPUS.open("a", encoding="utf-8", newline="\n") as f:
        for i in new:
            f.write(json.dumps(to_row(store.items[i], newest), ensure_ascii=False) + "\n")
    print(f"Added {len(new)} items to {CORPUS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
