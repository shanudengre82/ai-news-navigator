"""Run the real app with a small made-up corpus and scripted models: no downloads, no GPU, no tokens.

    python scripts/dev_app.py            # then open http://127.0.0.1:7860

For working on the interface and for checking the chat end to end. The answers are canned; everything around them
(guardrails, retrieval, session limits, the map) is the real code. Set DEV_LATENCY (seconds per model call) to see
the working states, and CHAT_MAX_TURNS to reach the limit sooner. Ask something containing "fail" to see an error.
Set DEV_USER to a made-up username to work on signing in, warnings and blocks as on a Space, and ADMIN_USERS to the same
name to see what only the owner sees: the Post and Sources tabs and the recorded traces. Without it there is no
sign-in and you are "local", with the owner's rights.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

TOPICS = {
    "test-time compute": ["reasoning", "verifier", "search", "chain of thought", "math"],
    "LoRA fine-tuning": ["low-rank", "adapter", "quantization", "memory", "efficient"],
    "retrieval-augmented generation": ["citation", "retriever", "faithful", "reranker", "grounding"],
    "video diffusion": ["editing", "generation", "temporal", "latent", "consistency"],
    "AI agents": ["tool use", "browser", "planning", "benchmark", "environment"],
    "speculative decoding": ["draft model", "inference", "latency", "acceptance", "serving"],
}
KINDS = ["A survey of", "Scaling", "Rethinking", "Towards faster", "Benchmarking", "Understanding", "Simple", "Robust"]


class WordEmbeddings:
    """Hashed bag of words: texts that share words end up close, which is all the map and search need here."""

    def _one(self, text: str) -> list[float]:
        v = np.zeros(128)
        for w in re.findall(r"[a-z]{3,}", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 128] += 1
        return (v / (np.linalg.norm(v) or 1)).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)


class ScriptedLLM:
    """Answers each prompt of the RAG graph in the shape it asks for, and records every prompt it was sent."""

    def __init__(self):
        self.prompts: list[str] = []

    def invoke(self, messages):
        text = messages[0].content
        self.prompts.append(text)
        time.sleep(float(os.getenv("DEV_LATENCY", "0")))

        class Reply:
            content = self.reply(text)
        return Reply()

    @staticmethod
    def reply(text: str) -> str:
        if "standalone_question" in text:
            q = re.search(r"Latest query: (.*)", text).group(1)
            papers = re.findall(r"\(1\) ([^;\n]+)", text)
            follow = bool(re.search(r"\b(it|its|they|them|those|these|that|first|second)\b", q, re.I)) and papers
            alone = f"{q.rstrip('?')} ({papers[-1].rstrip('…')})?" if follow else q
            return json.dumps({"standalone_question": alone, "intent": alone, "search_queries": [alone],
                               "date_window_days": None, "source_type": "any"})
        if "search_queries" in text:
            q = re.search(r"Query: (.*)", text).group(1)
            return json.dumps({"intent": q, "search_queries": [q], "date_window_days": None, "source_type": "any"})
        if text.startswith("Judge"):
            n = len(re.findall(r"^\[\d+\]", text, re.M))
            return json.dumps([{"doc": i, "relevant": True, "digest": "What this item adds, in one line."}
                               for i in range(1, n + 1)])
        q = re.findall(r"Query: (.*)", text)[-1]
        if "fail" in q.lower():
            raise RuntimeError("You have exceeded your GPU quota (scripted)")
        return (f"Recent work approaches this from two sides. Some papers change the method itself [1][2], while others "
                f"measure where it breaks down [3].\n\nThe results agree on the main trade-off between cost and "
                f"quality, although the setups differ [2].\n\n**Start with** [1] because it frames the question best.")


class OverlapReranker:
    def __init__(self, *_, **__):
        pass

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(re.findall(r"[a-z]{4,}", query.lower()))
        return [min(0.7, len(q & set(re.findall(r"[a-z]{4,}", p.lower()))) / max(1, len(q))) for p in passages]


def sample_items(per_topic: int = 45) -> list:
    from ai_news.schema import NewsItem
    rng, now, out = random.Random(7), datetime.now(timezone.utc), []
    for t, (topic, words) in enumerate(TOPICS.items()):
        for i in range(per_topic):
            a, b = rng.sample(words, 2)
            blog = i % 9 == 4
            out.append(NewsItem(
                title=f"{rng.choice(KINDS)} {topic} with {a} and {b} {i + 1}",
                summary=f"We study {topic}. The method combines {a} with {b} and reports gains on {rng.choice(words)}.",
                url=f"https://example.com/post/{t}-{i}" if blog else f"https://arxiv.org/abs/26{t + 1:02d}.{i:05d}",
                source="Hugging Face Blog" if blog else "arXiv", source_type="blog" if blog else "paper",
                published=(now - timedelta(days=rng.random() * 20)).replace(microsecond=0).isoformat(),
                upvotes=rng.choice([0, 0, 0, 3, 12, 48])))
    return out


def fake_sign_in(name: str) -> None:
    """Let the sign-in button sign in `name`. Gradio's own local version needs a real Hugging Face token."""
    import gradio.oauth
    info = {"access_token": "fake", "token_type": "bearer", "expires_in": 28800, "id_token": "fake", "scope": "openid profile",
            "expires_at": int(time.time()) + 28800,
            "userinfo": {"sub": f"dev-{name}", "name": name, "preferred_username": name, "profile": "", "picture": ""}}
    gradio.oauth._get_mocked_oauth_info = lambda: info


def load_app(items: list | None = None):
    """Import app.py with the models replaced; returns (module, scripted LLM)."""
    os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="ainews-dev-"))
    os.environ.update(REFRESH_HOURS="1000000", DATASET_REPO="", LLM_BACKEND="local")
    if os.getenv("DEV_USER"):
        os.environ.setdefault("LOGIN_REQUIRED", "true")
        fake_sign_in(os.environ["DEV_USER"])
    import ai_news.llm as models
    from ai_news.fetchers import arxiv
    llm = ScriptedLLM()
    models.load_chat_model = lambda *a, **k: llm
    models.load_embeddings = lambda *a, **k: WordEmbeddings()
    models.TwoStageReranker = OverlapReranker
    arxiv.search = lambda q: []
    from ai_news import scheduler
    scheduler.start = lambda *a, **k: None
    import app
    if not app.store.items:
        app.store.add(items if items is not None else sample_items())
    return app, llm


if __name__ == "__main__":
    app, _ = load_app()
    head = (f"<script>{app.THEME_JS}</script>{app.FONTS_HEAD}<script>{app.FIT_JS}</script>"
            f"<script>{app.CITE_JS}{app.POP_JS}</script>")
    app.demo.queue(default_concurrency_limit=2).launch(
        theme=app.theme(), css=app.CSS, head=head, mcp_server=True, show_error=True,
        server_name=os.getenv("HOST", "127.0.0.1"), server_port=int(os.getenv("PORT", "7860")))
