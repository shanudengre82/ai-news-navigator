import atexit
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Before anything from ai_news is imported: its settings read these once, on import. Set any later, the tests would use
# the real ./data, where the attacks they send add up to a block of the "local" user.
DATA = Path(tempfile.mkdtemp(prefix="ainews-tests-"))
atexit.register(shutil.rmtree, DATA, ignore_errors=True)
os.environ["DATA_DIR"] = str(DATA)
os.environ["TRACE_LOG_PATH"] = str(DATA / "traces.jsonl")
os.environ.pop("USERS_REPO", None)  # nor the shared list of warnings and blocks

from ai_news.schema import NewsItem  # noqa: E402
from ai_news.store import CorpusStore  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"


def days_ago(n: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=n)).replace(microsecond=0).isoformat()


def make_item(title, summary="", source="arXiv", source_type="paper", age_days=1.0, url=None, upvotes=0):
    return NewsItem(title=title, summary=summary, source=source, source_type=source_type,
                    published=days_ago(age_days), url=url or f"https://example.com/{abs(hash(title))}",
                    upvotes=upvotes)


@pytest.fixture
def items():
    return [
        make_item("Test-time compute scaling for reasoning models",
                  "We scale inference compute with verifiers and search to improve math reasoning.", age_days=2),
        make_item("Efficient LoRA fine-tuning of vision transformers",
                  "Low-rank adapters for ViT image classification.", age_days=10),
        make_item("Introducing our new open-weight multimodal model",
                  "A blog post announcing a vision-language model with open weights.",
                  source="Hugging Face Blog", source_type="blog", age_days=1),
        make_item("Retrieval-augmented generation survey",
                  "A survey of RAG: retrievers, rerankers, and generation with citations.", age_days=40),
        make_item("Diffusion models for video editing",
                  "Soft masks for pixel-level video diffusion editing.", age_days=200),
    ]


@pytest.fixture(scope="session")
def live():
    """The real app.py with scripted models, and its scripted LLM. Once for all tests: app.py is imported only once,
    so a second load_app would return an LLM that the app does not use."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from dev_app import load_app
    return load_app()


@pytest.fixture(autouse=True)
def _isolate_trace_log(tmp_path, monkeypatch):
    """Ensure unit tests never write to the real data/guardrail_traces.jsonl file."""
    import ai_news.observability as obs
    from dataclasses import replace

    isolated = replace(obs.default_settings, trace_log_path=tmp_path / "guardrail_traces.jsonl")
    monkeypatch.setattr(obs, "default_settings", isolated)


@pytest.fixture
def store(tmp_path, items):
    s = CorpusStore(tmp_path, DeterministicFakeEmbedding(size=32))
    s.add(items)
    return s
