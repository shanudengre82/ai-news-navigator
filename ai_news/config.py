"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    hf_token: str | None = field(default_factory=lambda: os.getenv("HF_TOKEN"))
    # HF Dataset repo that persists the corpus + FAISS index, e.g. "user/ai-news-corpus".
    dataset_repo: str | None = field(default_factory=lambda: os.getenv("DATASET_REPO") or None)
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", ROOT / "data")))
    sources_file: Path = field(default_factory=lambda: Path(os.getenv("SOURCES_FILE", ROOT / "config" / "sources.yaml")))

    # "local" = transformers pipeline in-process (ZeroGPU / local GPU / CPU); "api" = HF Inference API.
    llm_backend: str = field(default_factory=lambda: os.getenv("LLM_BACKEND", "local"))
    llm_model_id: str = field(default_factory=lambda: os.getenv("LLM_MODEL_ID", "Qwen/Qwen2.5-7B-Instruct"))
    llm_max_new_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_NEW_TOKENS", "700")))
    embed_model_id: str = field(default_factory=lambda: os.getenv("EMBED_MODEL_ID", "BAAI/bge-small-en-v1.5"))
    rerank_model_id: str = field(default_factory=lambda: os.getenv("RERANK_MODEL_ID", "BAAI/bge-reranker-base"))
    # Stage-2 fine cross-encoder re-reranker. On ZeroGPU Spaces (SPACE_ID set), default to a lightweight
    # CPU cross-encoder so ZeroGPU's torch.move() only transfers Qwen + Stage-1 (bfloat16) to the GPU.
    rerank_stage2_model_id: str | None = field(default_factory=lambda: (
        None if os.getenv(
            "RERANK_STAGE2_MODEL_ID",
            "cross-encoder/ms-marco-MiniLM-L-6-v2" if os.getenv("SPACE_ID") else "BAAI/bge-reranker-v2-m3",
        ).strip().lower() in {"", "none", "false", "0"}
        else os.getenv(
            "RERANK_STAGE2_MODEL_ID",
            "cross-encoder/ms-marco-MiniLM-L-6-v2" if os.getenv("SPACE_ID") else "BAAI/bge-reranker-v2-m3",
        ).strip()
    ))
    rerank_stage2_device: str | None = field(default_factory=lambda: (
        os.getenv("RERANK_STAGE2_DEVICE", "cpu" if os.getenv("SPACE_ID") else "").strip() or None
    ))
    rerank_stage1_top_k: int = field(default_factory=lambda: int(
        os.getenv("RERANK_STAGE1_TOP_K", "25" if os.getenv("SPACE_ID") else "40")
    ))
    rerank_stage2_weight: float = field(default_factory=lambda: float(os.getenv("RERANK_STAGE2_WEIGHT", "0.7")))
    rerank_mmr_lambda: float = field(default_factory=lambda: float(os.getenv("RERANK_MMR_LAMBDA", "0.85")))

    # "fetch": the Space fetches feeds itself; "pull": it only re-downloads the snapshot that the
    # GitHub Action (.github/workflows/refresh-corpus.yml) pushes to DATASET_REPO.
    refresh_mode: str = field(default_factory=lambda: os.getenv("REFRESH_MODE", "fetch").strip().lower())
    lookback_days: int = field(default_factory=lambda: int(os.getenv("LOOKBACK_DAYS", "30")))
    retention_days: int = field(default_factory=lambda: int(os.getenv("RETENTION_DAYS", "0")))
    corpus_min_year: int = field(default_factory=lambda: int(os.getenv("CORPUS_MIN_YEAR", "2010")))
    refresh_hours: float = field(default_factory=lambda: float(os.getenv("REFRESH_HOURS", "168")))
    refresh_on_start: bool = field(default_factory=lambda: _bool("REFRESH_ON_START", False))
    push_to_hub: bool = field(default_factory=lambda: _bool("PUSH_TO_HUB", True))

    # Weekly 3D research map cache + inference token optimizations
    map_refresh_days: float = field(default_factory=lambda: float(os.getenv("MAP_REFRESH_DAYS", "7")))
    fast_analyze: bool = field(default_factory=lambda: _bool("FAST_ANALYZE", True))
    grade_top: int = field(default_factory=lambda: int(os.getenv("GRADE_TOP", "6")))
    grade_skip_threshold: float = field(default_factory=lambda: float(os.getenv("GRADE_SKIP_THRESHOLD", "0.75")))
    query_cache_size: int = field(default_factory=lambda: int(os.getenv("QUERY_CACHE_SIZE", "64")))

    # Guardrails & PII checks
    guardrails_enabled: bool = field(default_factory=lambda: _bool("GUARDRAILS_ENABLED", True))
    guardrails_pii_mode: str = field(default_factory=lambda: os.getenv("GUARDRAILS_PII_MODE", "redact").strip().lower())
    guardrails_max_query_chars: int = field(default_factory=lambda: int(os.getenv("GUARDRAILS_MAX_QUERY_CHARS", "200")))
    max_retrieved_posts: int = field(default_factory=lambda: int(os.getenv("MAX_RETRIEVED_POSTS", "10")))

    # Chat sessions: when a chat is full the visitor starts a new one; memory is what the model sees of it
    chat_max_turns: int = field(default_factory=lambda: int(os.getenv("CHAT_MAX_TURNS", "12")))
    chat_max_tokens: int = field(default_factory=lambda: int(os.getenv("CHAT_MAX_TOKENS", "6000")))
    chat_warn_at: float = field(default_factory=lambda: float(os.getenv("CHAT_WARN_AT", "0.75")))
    chat_memory_tokens: int = field(default_factory=lambda: int(os.getenv("CHAT_MEMORY_TOKENS", "900")))

    # Users: who must sign in, who sees the traces, and when repeated attacks lead to a block
    on_space: bool = field(default_factory=lambda: bool(os.getenv("SPACE_ID")))
    login_required: bool = field(default_factory=lambda: _bool("LOGIN_REQUIRED", bool(os.getenv("SPACE_ID"))))
    admin_users: tuple[str, ...] = field(default_factory=lambda: tuple(
        u.strip() for u in (os.getenv("ADMIN_USERS") or os.getenv("SPACE_AUTHOR_NAME") or "").split(",") if u.strip()))
    max_warnings: int = field(default_factory=lambda: max(1, int(os.getenv("MAX_WARNINGS", "3"))))
    # Private HF Dataset repo that keeps warnings and blocks across restarts, e.g. "user/ai-news-users".
    users_repo: str | None = field(default_factory=lambda: os.getenv("USERS_REPO") or None)

    # Provider-agnostic observability ("auto", "local", "none", "langfuse", or a registered custom backend).
    # By default, per-prompt PII-redacted guardrail traces are recorded locally to JSONL and also sent to
    # Langfuse whenever LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are configured.
    observability_backend: str = field(default_factory=lambda: os.getenv("OBSERVABILITY_BACKEND", "auto").strip().lower())
    trace_local_enabled: bool = field(default_factory=lambda: _bool("TRACE_LOCAL_ENABLED", True))
    trace_log_path: Path = field(default_factory=lambda: Path(
        os.getenv("TRACE_LOG_PATH", str(Path(os.getenv("DATA_DIR", ROOT / "data")) / "guardrail_traces.jsonl"))
    ))
    trace_max_entries: int = field(default_factory=lambda: int(os.getenv("TRACE_MAX_ENTRIES", "500")))
    langfuse_public_key: str | None = field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY") or None)
    langfuse_secret_key: str | None = field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY") or None)
    langfuse_host: str = field(default_factory=lambda: os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"))
    langfuse_enabled: bool = field(default_factory=lambda: _bool(
        "LANGFUSE_ENABLED", bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))))
    langfuse_llm_judge: bool = field(default_factory=lambda: _bool("LANGFUSE_LLM_JUDGE", False))


settings = Settings()
