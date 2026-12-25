"""Which models can be tried for each step: the curated shortlist plus live Hugging Face Hub search."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path

import httpx
import yaml

STEPS = ("embed", "rerank", "generate")
STEP_NAMES = {"embed": "Retrieval (embedding)", "rerank": "Reranking", "generate": "Answer generation"}
MODELS_FILE = Path(__file__).with_name("models.yaml")
HUB = "https://huggingface.co"
# Hub task tags to search per step. Recent small chat models are often tagged image-text-to-text.
HUB_TASKS = {"embed": ("sentence-similarity", "feature-extraction"), "rerank": ("text-ranking",),
             "generate": ("text-generation", "image-text-to-text")}
DEFAULT_MAX_PARAMS_M = {"embed": 700, "rerank": 700, "generate": 9000}
_PACKED = ("gguf", "awq", "gptq", "bnb", "mlx", "4bit", "8bit", "4-bit", "8-bit", "fp8", "onnx", "openvino")


@dataclass(frozen=True)
class ModelSpec:
    step: str
    id: str
    params_m: float | None = None
    license: str = "?"
    baseline: str | None = None     # "space" = what the Space runs today, "local" = the default off the Space
    gated: bool = False
    query_prompt: str = ""
    doc_prompt: str = ""
    ollama: str = ""
    published: float | None = None
    note: str = ""
    downloads: int | None = None
    remote_code: bool = False       # needs trust_remote_code; the bench lists these but never runs them

    @property
    def space_gb(self) -> float | None:
        """Approximate size of the weights in bfloat16, i.e. what the Space would hold (2 bytes a parameter)."""
        return round(self.params_m * 2 / 1000, 2) if self.params_m else None


def load_shortlist(path: Path = MODELS_FILE) -> list[ModelSpec]:
    known = {f.name for f in fields(ModelSpec)}
    out = []
    for step, entries in yaml.safe_load(path.read_text(encoding="utf-8")).items():
        if step not in STEPS:
            raise ValueError(f"{path.name}: unknown step {step!r}")
        for e in entries:
            if extra := set(e) - known:
                raise ValueError(f"{path.name}: unknown fields {sorted(extra)} for {e.get('id')}")
            out.append(ModelSpec(step=step, **e))
    return out


def shortlist(step: str) -> list[ModelSpec]:
    return [m for m in load_shortlist() if m.step == step]


def baseline(step: str) -> ModelSpec:
    return next(m for m in shortlist(step) if m.baseline == "space")


def _get(path: str, params: list[tuple[str, str]] | None = None) -> object:
    token = os.getenv("HF_TOKEN")
    r = httpx.get(f"{HUB}{path}", params=params, timeout=20, follow_redirects=True,
                  headers={"Authorization": f"Bearer {token}"} if token else {})
    r.raise_for_status()
    return r.json()


_EXPAND = [("expand[]", k) for k in ("safetensors", "gated", "downloads", "cardData", "tags", "pipeline_tag")]


def _spec_from_hub(step: str, d: dict) -> ModelSpec:
    total = (d.get("safetensors") or {}).get("total")
    lic = (d.get("cardData") or {}).get("license") or "?"
    return ModelSpec(step=step, id=d["id"], params_m=round(total / 1e6) if total else None,
                     license=lic if isinstance(lic, str) else ", ".join(lic), gated=bool(d.get("gated")),
                     downloads=d.get("downloads"), remote_code="custom_code" in (d.get("tags") or []))


def hub_info(step: str, model_id: str) -> ModelSpec:
    return _spec_from_hub(step, _get(f"/api/models/{model_id}", _EXPAND))  # type: ignore[arg-type]


def discover(step: str, query: str = "", max_params_m: float | None = None, limit: int = 20,
             sort: str = "trendingScore") -> list[ModelSpec]:
    """Search the Hub for models that fit a step. `sort` is a Hub key: trendingScore, downloads, likes, lastModified."""
    cap = max_params_m or DEFAULT_MAX_PARAMS_M[step]
    found: dict[str, ModelSpec] = {}
    for task in HUB_TASKS[step]:
        params = [("pipeline_tag", task), ("sort", sort), ("direction", "-1"), ("limit", "100"), *_EXPAND]
        if query:
            params.append(("search", query))
        for d in _get("/api/models", params):  # type: ignore[union-attr]
            low = d["id"].lower()
            spec = _spec_from_hub(step, d)
            # Repacked copies hide the original; models without a known size can't be checked against the cap.
            if any(p in low for p in _PACKED) or spec.params_m is None or spec.params_m > cap:
                continue
            found.setdefault(spec.id, spec)
    known = {m.id: m for m in shortlist(step)}
    merged = [replace(known[i], downloads=s.downloads) if i in known else s for i, s in found.items()]
    if sort == "downloads":
        merged.sort(key=lambda m: -(m.downloads or 0))
    return merged[:limit]


def find_gguf(model_id: str) -> str | None:
    """The most downloaded GGUF copy of a Hub model, as a name Ollama can pull ("hf.co/<repo>:Q4_K_M")."""
    if model_id.lower().endswith("gguf"):
        return f"hf.co/{model_id}:Q4_K_M"
    hits = _get("/api/models", [("filter", f"base_model:quantized:{model_id}"), ("filter", "gguf"),
                                ("sort", "downloads"), ("direction", "-1"), ("limit", "1")])
    return f"hf.co/{hits[0]['id']}:Q4_K_M" if hits else None  # type: ignore[index]


def resolve(step: str, model_id: str) -> ModelSpec:
    """A runnable spec for a shortlist id, an Ollama tag from the shortlist, or any other Hub model id."""
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}")
    model_id = model_id.strip()
    for m in shortlist(step):
        if model_id in (m.id, m.ollama):
            return m
    if step == "generate" and ("/" not in model_id or model_id.startswith("hf.co/")):
        return ModelSpec(step=step, id=model_id, ollama=model_id, note="Ollama name typed by hand")
    spec = hub_info(step, model_id)
    if spec.remote_code:
        raise ValueError(f"{model_id} needs trust_remote_code, which the bench does not run")
    if step == "generate":
        name = find_gguf(model_id)
        if not name:
            raise ValueError(f"no GGUF copy of {model_id} found on the Hub, so Ollama can't run it")
        spec = replace(spec, ollama=name)
    return spec
