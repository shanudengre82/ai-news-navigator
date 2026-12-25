"""Runs the candidate models: generators through Ollama, embedders and rerankers through sentence-transformers."""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Iterable, Iterator

import httpx
import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from bench.registry import ModelSpec


class BackendError(RuntimeError):
    """The model could not be run. The question is reported as failed and retried on the next run."""


# ------------------------------------------------------------------ Ollama
def ollama_url() -> str:
    """OLLAMA_HOST as a URL. The server's own setting may be a bare host or 0.0.0.0, which clients can't dial."""
    raw = os.getenv("OLLAMA_HOST", "").strip() or "127.0.0.1:11434"
    if "://" not in raw:
        raw = f"http://{raw}"
    raw = raw.rstrip("/").replace("//0.0.0.0", "//127.0.0.1")
    return raw if re.search(r":\d+$", raw) or raw.startswith("https://") else f"{raw}:11434"


def is_pulled(name: str, pulled: Iterable[str]) -> bool:
    """Ollama ignores case, and a name without a tag means ":latest"."""
    have, name = {n.lower() for n in pulled}, name.lower()
    return name in have or (":" not in name.split("/")[-1] and f"{name}:latest" in have)


class Ollama:
    def __init__(self, url: str | None = None, transport: httpx.BaseTransport | None = None):
        self.url = url or ollama_url()
        # Loading a 7B model and reading a prompt on CPU can take minutes, so only connecting is kept short.
        self._http = httpx.Client(base_url=self.url, transport=transport, timeout=httpx.Timeout(900, connect=5))
        self._thinks: dict[str, bool] = {}

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        try:
            r = self._http.request(method, path, json=body)
        except httpx.ConnectError as e:
            raise BackendError(f"Ollama is not reachable at {self.url}. Start it, or set OLLAMA_HOST.") from e
        except httpx.HTTPError as e:
            raise BackendError(f"Ollama request failed: {type(e).__name__}: {e}") from e
        if r.status_code >= 400:
            try:
                msg = r.json().get("error", r.text)
            except ValueError:
                msg = r.text
            raise BackendError(f"Ollama: {msg}"[:300])
        return r.json()

    def version(self) -> str:
        return self._call("GET", "/api/version")["version"]

    def pulled(self) -> dict[str, int]:
        """Model name -> size in bytes, for everything already downloaded."""
        return {m["name"]: m.get("size", 0) for m in self._call("GET", "/api/tags").get("models", [])}

    def has(self, name: str) -> bool:
        return is_pulled(name, self.pulled())

    def thinks(self, name: str) -> bool:
        if name not in self._thinks:
            self._thinks[name] = "thinking" in (self._call("POST", "/api/show", {"model": name}).get("capabilities") or [])
        return self._thinks[name]

    def pull(self, name: str) -> Iterator[str]:
        try:
            with self._http.stream("POST", "/api/pull", json={"model": name}) as r:
                if r.status_code >= 400:
                    raise BackendError(f"Ollama: {r.read().decode(errors='replace')}"[:300])
                for line in r.iter_lines():
                    ev = json.loads(line) if line.strip() else {}
                    if "error" in ev:
                        raise BackendError(f"Ollama: {ev['error']}")
                    done, total = ev.get("completed"), ev.get("total")
                    yield f"{ev.get('status', '')} {done / total:.0%}" if done and total else ev.get("status", "")
        except httpx.HTTPError as e:
            raise BackendError(f"Ollama pull failed: {type(e).__name__}: {e}") from e

    def unload(self, name: str) -> None:
        """Free the model's memory before the next candidate loads."""
        try:
            self._call("POST", "/api/generate", {"model": name, "keep_alive": 0})
        except BackendError:
            pass


class OllamaChat:
    """The two methods RagNodes uses on a chat model: `bind(max_new_tokens=...)` and `invoke(messages)`.

    RagNodes sets its token limits under the transformers name `max_new_tokens`; Ollama's is `num_predict`. A stock
    client rejects the unknown name, RagNodes then retries without any limit, and the bench would measure a
    different pipeline from the one on the Space. So the name is translated here.
    """

    _ROLES = {"human": "user", "ai": "assistant", "system": "system"}

    def __init__(self, client: Ollama, model: str, max_new_tokens: int = 700, num_ctx: int = 4096, seed: int = 7):
        self.client, self.model = client, model
        self.max_new_tokens, self.num_ctx, self.seed = max_new_tokens, num_ctx, seed
        self.calls: list[dict] = []  # shared with bound copies

    def bind(self, max_new_tokens: int | None = None, **_) -> "OllamaChat":
        bound = copy.copy(self)
        if max_new_tokens:
            bound.max_new_tokens = int(max_new_tokens)
        return bound

    def invoke(self, messages, config=None, **_) -> AIMessage:
        body = {"model": self.model, "stream": False, "keep_alive": "10m",
                "messages": [{"role": self._ROLES.get(m.type, "user"), "content": m.content} for m in messages],
                "options": {"num_predict": self.max_new_tokens, "num_ctx": self.num_ctx, "temperature": 0,
                            "seed": self.seed}}
        t0 = time.perf_counter()
        try:
            if self.client.thinks(self.model):
                body["think"] = False  # hidden reasoning would eat the token budget
            d = self.client._call("POST", "/api/chat", body)
        except BackendError as e:
            self.calls.append({"error": str(e), "text": "", "seconds": time.perf_counter() - t0})
            raise
        text = re.sub(r"<think>.*?</think>\s*", "", d["message"].get("content") or "", flags=re.S)
        load = d.get("load_duration", 0) / 1e9
        self.calls.append({"text": text, "prompt_tokens": d.get("prompt_eval_count", 0),
                           "output_tokens": d.get("eval_count", 0), "limit": self.max_new_tokens,
                           "cut_off": d.get("done_reason") == "length",
                           # time to load the weights is a one-off, not part of answering
                           "seconds": max(0.0, time.perf_counter() - t0 - load)})
        return AIMessage(content=text)

    def take_calls(self) -> list[dict]:
        """Calls since the last take. Raises if any failed: RagNodes hides LLM errors behind fallbacks, and scoring
        a fallback as if it were the model's answer would be wrong."""
        calls = self.calls[:]
        self.calls.clear()
        # RagNodes retries a failed call once; a failure that then succeeded is fine.
        if calls and "error" in calls[-1]:
            raise BackendError(calls[-1]["error"])
        if any("error" in a and "error" in b for a, b in zip(calls, calls[1:])):
            raise BackendError(next(c["error"] for c in calls if "error" in c))
        return [c for c in calls if "error" not in c]


# ------------------------------------------------------------------ sentence-transformers
def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def free_memory() -> None:
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def slug(model_id: str) -> str:
    return re.sub(r"[^\w.-]+", "_", model_id)


def _runnable(spec: ModelSpec) -> None:
    if spec.remote_code:
        raise BackendError(f"{spec.id} needs trust_remote_code, which the bench does not run")
    if spec.gated and not (os.getenv("HF_TOKEN") or _hub_login()):
        raise BackendError(f"{spec.id} is gated: accept its terms on huggingface.co, then set HF_TOKEN")


def _hub_login() -> bool:
    from huggingface_hub import get_token
    return bool(get_token())


class CachedEmbeddings(Embeddings):
    """An embedding model whose vectors are kept on disk, so a corpus is embedded once per model.

    The model loads on first real use; a fully cached run never loads it.
    """

    def __init__(self, spec: ModelSpec, cache_dir: Path, inner: Embeddings | None = None):
        self.spec, self._inner = spec, inner
        # Prompts change the vectors, so they are part of the cache name.
        tag = hashlib.sha1(f"{spec.query_prompt}|{spec.doc_prompt}".encode()).hexdigest()[:8]
        self.path = Path(cache_dir) / f"emb_{slug(spec.id)}_{tag}.npz"
        self._cache: dict[str, np.ndarray] = {}
        self.docs_per_s: float | None = None
        if self.path.exists():
            z = np.load(self.path)
            self._cache = dict(zip(z["keys"].tolist(), z["vecs"]))
            self.docs_per_s = float(z["docs_per_s"]) or None

    @property
    def inner(self) -> Embeddings:
        if self._inner is None:
            _runnable(self.spec)
            from langchain_huggingface import HuggingFaceEmbeddings
            doc = {"normalize_embeddings": True, "batch_size": 32}
            query = {"normalize_embeddings": True}
            if self.spec.doc_prompt:
                doc["prompt"] = self.spec.doc_prompt
            if self.spec.query_prompt:
                query["prompt"] = self.spec.query_prompt
            kwargs: dict = {"device": device()}
            if kwargs["device"] == "cpu":  # half-precision weights run many times slower on most CPUs
                import torch
                kwargs["model_kwargs"] = {"dtype": torch.float32}
            self._inner = HuggingFaceEmbeddings(model_name=self.spec.id, model_kwargs=kwargs,
                                                encode_kwargs=doc, query_encode_kwargs=query)
        return self._inner

    @staticmethod
    def _key(kind: str, text: str) -> str:
        return hashlib.sha1(f"{kind}:{text}".encode()).hexdigest()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=np.array(list(self._cache)), vecs=np.stack(list(self._cache.values())),
                 docs_per_s=self.docs_per_s or 0.0)
        tmp.replace(self.path)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key("d", t) for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in self._cache}
        if missing:
            model = self.inner  # load before starting the clock
            t0 = time.perf_counter()
            vecs = model.embed_documents(list(missing.values()))
            if len(missing) >= 32:  # smaller batches say little about speed
                self.docs_per_s = len(missing) / (time.perf_counter() - t0)
            self._cache.update({k: np.asarray(v, dtype="float32") for k, v in zip(missing, vecs)})
            self._save()
        return [self._cache[k].tolist() for k in keys]

    def embed_query(self, text: str) -> list[float]:
        k = self._key("q", text)
        if k not in self._cache:
            self._cache[k] = np.asarray(self.inner.embed_query(text), dtype="float32")
            self._save()
        return self._cache[k].tolist()


def load_scorer(spec: ModelSpec):
    """The app's own cross-encoder wrapper, so scores mean the same here as in production."""
    _runnable(spec)
    from ai_news.reranker import CrossEncoderScorer
    try:
        scorer = CrossEncoderScorer(spec.id, device=device(), max_length=512, batch_size=16)
        if scorer.device == "cpu":
            scorer.model.float()  # as for embedders: compare speeds at full precision
        return scorer
    except Exception as e:
        raise BackendError(f"could not load {spec.id}: {type(e).__name__}: {e}"[:300]) from e
