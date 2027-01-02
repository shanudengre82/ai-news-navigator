---
title: AI News & Research Navigator
emoji: 🛰️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.30.0
app_file: app.py
python_version: "3.12"
short_description: Agentic RAG search over the latest AI papers & news
startup_duration_timeout: 1h
license: apache-2.0
hf_oauth: true
tags:
  - rag
  - langgraph
  - langchain
  - arxiv
  - mcp-server
---

# 🛰️ AI News & Research Navigator

Keep up with AI research without paying for anything. The app collects new papers and posts from open sources, then lets you search them in two ways:

- **Ask**: a chat over an agentic RAG pipeline in **LangGraph**, using **LangChain** components and an open LLM (Qwen2.5-7B-Instruct on ZeroGPU). You get an overall summary with citations, then every matching reference (not a fixed top-N), each with a short summary; sort and filter the list afterwards by relevance, date, upvotes, type or source. Ask follow-ups in the same chat, up to 12 questions; it warns you near the end, then offers a fresh chat or one that continues from your last question. The panel beside the chat holds the references, the *sieve* (how the collection was narrowed at each step: pulled, reranked, reviewed, listed) and your past chats, grouped by day, week and month; click one to bring it back instantly and go on (saved in your own browser only). Asking needs a Hugging Face sign-in; the owner can see who asked what, with personal data masked, and three attempts to break the assistant block an account.
- **Browse**: the last 10 days of papers and posts, grouped by date with the most upvoted first. On top are the size of the collection and a chart of new papers per day; pick a day in it to see all of that day. Type keywords and the same list becomes a BM25 search over the whole collection, with every match (50 at a time). Filter by source, type and date and choose the sort order in either case. Put a phrase in `"quotes"` to require it word for word.
- **Research map**: above the chat, a 3D map of every paper follows the conversation: each answer lights up and numbers its references, and earlier ones stay faint. Click a citation to fly to that paper, or expand the map to explore it. Newer papers have a stronger colour. Topics are found automatically and grouped into up to eight fields, each with its own colour; the same colour tags a paper's topic in the Ask references and the Browse list. Each paper links to its nearest papers, and you can fly around and hop from paper to paper.
- **Themes**: pick Ink, Black and white, Sunset (yellow and orange) or Ocean from the menu at the top right; each has a light and a dark version, and your choice is remembered in your browser.
- **Post** (only the app's owner sees this tab): pick a topic (computer vision, time series forecasting, AI agents… or your own) and get a ready-to-post LinkedIn roundup of its papers and blog posts from the last 7 days. Tick or untick items, add more by keyword, edit the text and copy it; the preview shows its links in bold, and a click opens the page. *Rewrite with AI* polishes the draft with the same open LLM.

## Sources (all free and open; edit `config/sources.yaml`)
| Kind | Sources |
|---|---|
| Papers | arXiv API (cs.AI, cs.CL, cs.LG, cs.CV, cs.MA, cs.IR, stat.ML), Hugging Face Daily Papers (community upvotes) |
| Blogs / news | Hugging Face, Google Research, Google DeepMind, OpenAI, Microsoft Research, BAIR, MIT News AI, The Gradient, Lil'Log, Ahead of AI, Simon Willison, NVIDIA, AWS ML, Import AI, MarkTechPost, TechCrunch AI |

<!-- about:start -->
## How it's built

AI Research Navigator collects new AI papers and posts from free, open sources every day. It then helps you
decide what to read. Search finds items by keyword. The assistant reads your question, searches the
collection, keeps everything that is relevant and writes a short summary that cites the best of it,
followed by every matching reference.

Everything here is open source and runs on free tiers: Hugging Face Spaces with ZeroGPU for the app, a
Hugging Face dataset for storage and GitHub Actions for the daily collection. No paid API is involved.

### System architecture and data flow

```mermaid
flowchart TD
    subgraph Ingestion["1. Daily Data Ingestion & Sync (CPU / GitHub Actions)"]
        S1["arXiv API & RSS"] --> F["Fetchers & Deduplication"]
        S2["HF Daily Papers"] --> F
        S3["AI Blog RSS Feeds"] --> F
        F --> E["BGE-small-en-v1.5 Embeddings"]
        E --> Store[("CorpusStore: items.parquet + index.faiss + BM25")]
        Store <--> HFDS[("HF Dataset Repo")]
    end

    subgraph Entry["2. User Interfaces & API"]
        UI_Ask["Ask Tab / MCP Tool"]
        UI_Browse["Browse Tab (Last 10 Days & BM25 Search)"]
        UI_Map["3D Research Map (FAISS KMeans + PCA)"]
        UI_Post["Post Tab (Weekly LinkedIn Draft, Owner Only)"]
    end

    Store --> UI_Browse
    Store --> UI_Map
    Store --> UI_Post

    subgraph RAG["3. Guardrailed Corrective-RAG Pipeline (LangGraph + ZeroGPU)"]
        UI_Ask --> IG["input_guardrail: PII Redaction, Length, Injection & Safety"]
        IG -->|"Blocked"| BlockOut["Safe Refusal Response"]
        IG -->|"Allowed (PII Redacted)"| Analyze["analyze_query (LLM JSON: intent, queries, filters)"]
        Analyze --> Retrieve["retrieve (BM25 + FAISS -> RRF Top 300)"]
        Store -.-> Retrieve
        Retrieve --> Rerank["rerank (Stage 1 bge-reranker-base -> Stage 2 bge-reranker-v2-m3 -> MMR Diversity)"]
        Rerank --> Sanitize["Sanitize Retrieved Abstracts (Indirect Injection Defense)"]
        Sanitize --> Grade["grade_documents (LLM Judge + Digests)"]
        Grade -->|"Few relevant (retry 0)"| Rewrite["rewrite_query (LLM)"]
        Rewrite --> Retrieve
        Grade -->|"Still few (retry 1)"| Live["live_search (arXiv API)"]
        Live -.->|"Grows corpus"| Store
        Live --> Rerank
        Grade -->|"Enough relevant / exhausted"| Gen["generate (Cited Prose + Start With)"]
        Gen --> OG["output_guardrail: Citation Grounding, URL Check & Output PII"]
        OG --> FinalOut["Answer + Sieve + Filterable References"]
    end

    subgraph PostAI["4. Guardrailed Post Rewrite"]
        UI_Post -->|"Rewrite with AI"| P_IG["Input Guardrail & PII Check"]
        P_IG --> P_LLM["LLM Polish (ZeroGPU)"]
        P_LLM --> P_OG["Output PII + Link Preservation Check"]
    end

    subgraph Obs["5. Provider-Agnostic Observability & Evaluation (Optional, Skipped When Unconfigured)"]
        LF_Trace["ObservabilityBackend (e.g. optional Langfuse or custom)"]
        LF_Spans["Structured Spans: Guardrails, Retrieve, Rerank, Grade"]
        LF_Scores["Automated Scores: Retrieval Quality & Answer Quality"]
        LF_Trace --> LF_Spans --> LF_Scores
    end

    RAG -.->|"Redacted objects & scores (flush before fork exit)"| Obs
    PostAI -.->|"Redacted trace & scores"| Obs
```

### How a question becomes a reading list

1. **Understand the question.** The LLM (Qwen2.5-7B-Instruct) turns your question into one to three search
   queries. It also notes any time window ("this month") and whether you want papers or blog posts.
2. **Find candidates.** Each query runs through two searches: keyword search (BM25) and meaning-based search
   (FAISS over BGE embeddings). The two rankings are merged with Reciprocal Rank Fusion into a wide pool of
   up to 300 items (a limit on compute, not on results).
3. **Rerank.** A cross-encoder (bge-reranker-base) reads the question and each candidate together and scores
   how well they match. Every item above a relevance threshold is kept, so a broad question can return a
   hundred matches and a narrow one a handful. Recent items and Hugging Face upvotes get a small boost.
   Each reference shows its **match %**: the reranker's estimate that it is relevant to your question.
4. **Review.** The LLM reads the 10 best matches, drops any that are off-topic and writes a short summary
   of each one it keeps.
5. **Try again if needed.** If fewer than 3 items pass the review, the LLM rewords the search and steps 2–4
   repeat (only new items are reviewed). If that still isn't enough, the app searches arXiv live.
6. **Answer.** The LLM writes an overall summary from the reviewed items and cites them as [1], [2] and so
   on. Below it comes every match: reviewed items with the model's summary, the rest with their abstract.
   You always get at least 5 references: if fewer match, the closest low-scoring items fill the list,
   marked "Low match" under a warning, so a weak result is never presented as a strong one.
   The list is built straight from the collection, so its titles and links can't be made up.

The Ask tab is a chat with the map of the papers above it. An
empty chat offers one example question, a different one each time; the "Examples" button next to "New chat" opens them
all. The panel beside the chat has three tabs. "References" lists the papers behind the latest answer, or behind any
earlier answer you click; open one to read its summary. "Steps" is the "sieve", with the real count at each step.
"History" holds your past chats. Sort and filter the references afterwards (relevance, newest, oldest, most upvoted;
type, date, source) without asking again; the [n] numbers stay attached to their items. On a phone the chat comes first,
then the panel, then the map.

### Chats, and why they end

A chat is limited to 12 questions (or about 6,000 tokens, if the answers run long). The meter above it counts them,
warns when 3 are left, and then the input gives way to two choices: start fresh, or continue in a new chat that
brings along only your last question and its three main papers. Three separate limits keep growth in check:

- **What the model reads.** Earlier turns reach it as a memory of at most 900 tokens, however long the chat: the last
  two turns in short form and one line for each older one. The code builds it without an LLM, so it costs no GPU time
  and cannot make anything up.
- **The chat.** The limit is checked on the server before any search or model runs, so a full chat costs nothing.
- **Your browser.** Past chats can be reopened only there: up to 40 of them or 2.5 MB, oldest dropped first.

Every follow-up goes through the whole pipeline and all its checks again. The LLM first rewrites it to stand on its
own ("how does the second one compare?" names the paper), and every later step works on that. The previous answer's
main papers get a place among the 10 candidates and are reranked and judged like the rest. The memory is context,
never a source: an answer can cite only what this question found. Blocked prompts are never remembered, and a saved
chat is screened again when you reopen it, because it comes from your browser.

### Signing in, warnings and blocks

Asking a question and rewriting a post with AI need a Hugging Face account; browsing, the map and post drafts do not. The
app records who asked what (personal data in the text is masked first), and only its owner can see those records.

A question that tries to break the system earns a warning: overriding the assistant's instructions, asking for passwords,
keys or personal data, asking for malware or similar harm, or abuse. The third warning blocks the account until the owner
clears it. Honest mistakes never count: an off-topic, overlong or medical, legal or financial question is only declined.
Neither does a question about self-harm, which gets a pointer to help instead. All of this is checked before the question
can reach the cache or a GPU. Programs that use the API or MCP server have no sign-in, so they are told apart by a keyed
hash of their network address, never the address itself.

### Searching the collection

The Browse tab is for searching and for the numbers. On top are the size of the collection, this week's new papers
compared with last week's, and a chart of new papers per day over the last 10 days. Pick a day in the chart to list what
was published then; pick it again to see every day. Below are the keyword search, the filters and the list.

### The landing page and the research map

The Ask tab opens on a 3D map of the papers with the chat under it; "Expand" gives the map most of the window.

The map follows the chat. Each answer lights up and numbers its references and moves the view to them; papers from
earlier answers stay faintly coloured, and the rest go grey. Click [2] in an answer to open that paper on the map and find it in the references. A
reference the map does not hold, such as a blog post or a live arXiv find, gets a temporary point with a dashed
number beside the papers closest to it in meaning.

The map follows Andrej Karpathy's "LLM wiki" idea, where notes link to the concept pages they belong to and to
one another, as in Obsidian's graph view. Here the collection builds the wiki itself, with no LLM and no extra
cost:

1. **Topics.** k-means clustering over the paper embeddings the search already uses finds up to 36 topics.
   Each topic is named by the title words that are most typical of it and rare elsewhere (tf-idf over titles).
2. **Links.** Every paper links to its topic and to its 4 nearest papers by meaning. A link is kept only if
   the pair is closer than 95% of random pairs, so the threshold suits whatever embedding model is in use.
3. **Layout.** A 3D projection of the embeddings (PCA) gives the starting positions, and a force layout
   settles them in the browser.

Drag to rotate, scroll to zoom and right-drag to pan. Click a paper to fly to it and see its nearest papers,
then click one of those to hop on. Click a topic, or one of the topic buttons above the map, to see its most
upvoted and newest papers. Newer papers are a stronger teal. The map covers up to 3,000 papers (upvoted ones
first, then the newest). It is rebuilt only when the collection changes and takes about a second on CPU.

### Interface

| Component | What it is | What it does in this project | Where |
|---|---|---|---|
| **Gradio** | A Python library for building web apps around ML models | Builds the whole interface: the tabs, the chat (`gr.Chatbot`) with its map, the reference list with its sort and filters, and the sieve. `gr.State` keeps the conversation per visitor without exposing it in the public API. Theme and CSS give the custom look. | `ai_news/ui.py`, `app.py` |
| **Gradio MCP server** + **`mcp`** | Model Context Protocol support built into Gradio; `mcp` is the protocol library it needs | Exposes the search and assistant functions as tools that other AI agents, such as Claude or Cursor, can call. The tool descriptions come from the functions' docstrings. | `app.py` (`mcp_server=True`) |
| **Google Fonts** (Newsreader, Hanken Grotesk) | Free web fonts | Newsreader, a serif made for screen reading, is used for titles, summaries and references. Hanken Grotesk is used for controls and metadata. | `ai_news/ui.py` |
| **3d-force-graph** (with **three.js**) | A WebGL library for interactive 3D force-directed graphs, built on three.js | Draws the research map: the orbit camera, fly-to animations, hover labels and the force layout. It loads from the jsDelivr CDN at a pinned version, so it is not a Python dependency. The page fetches the map data once through a Gradio server function, so the data is not part of the public API. | `ai_news/ui.py` (`MAP_JS`) |
| **Research map builder** | Our own code, using FAISS and NumPy | Reads the stored vectors back out of FAISS, clusters them into topics (`faiss.Kmeans`), names each topic by tf-idf over titles, links near neighbours (`IndexFlatIP`), projects to 3D with PCA and caches the result until the collection changes. | `ai_news/atlas.py` |
| **Iframe height reporter** | A small script in the page head (`FIT_JS`) | On huggingface.co the app runs inside an iframe that only grows when the app reports its height. Gradio's own reporter can stop growing after a few quick changes (a streaming answer, fonts loading), which left the page unable to scroll. The script measures the real content height and reports it whenever it changes. | `ai_news/ui.py`, `app.py` |

### Orchestration: LangChain and LangGraph

| Component | What it is | What it does in this project | Where |
|---|---|---|---|
| **LangGraph** | A library for building LLM workflows as graphs of steps with shared state | Runs the assistant as a `StateGraph` with seven nodes: analyze, retrieve, rerank, grade, rewrite, live search and generate. **Conditional edges** decide what happens after grading: answer, reword or search arXiv. **Streaming** sends each finished step to the page as it happens, which drives the sieve. | `ai_news/rag/graph.py`, `ai_news/rag/nodes.py`, `ai_news/rag/state.py` |
| **LangChain Core** (`langchain-core`) | The common interfaces of the LangChain ecosystem: messages, chat models and embeddings | Gives every model the same interface. The graph calls `llm.invoke([HumanMessage(...)])` whether the model runs locally or through an API. Tests swap in `FakeListChatModel` and `DeterministicFakeEmbedding`, so the whole pipeline is tested without downloading a model. | `ai_news/rag/nodes.py`, `tests/` |
| **`langchain-huggingface`** | LangChain's official Hugging Face integration | `HuggingFacePipeline` + `ChatHuggingFace` wrap the local transformers model with its chat template. `HuggingFaceEndpoint` is the alternative that calls the HF Inference API, for local development without a GPU. `HuggingFaceEmbeddings` produces the vectors used for search. | `ai_news/llm.py` |

### Models (all open weights, from the Hugging Face Hub)

| Component | What it is | What it does in this project | Where |
|---|---|---|---|
| **Qwen2.5-7B-Instruct** | A 7-billion-parameter open chat LLM from Alibaba's Qwen team | The "brain" of the assistant: it plans the searches, judges relevance, rewords searches and writes the cited answer. It returns structured JSON for the planning and judging steps. You can switch it with `LLM_MODEL_ID`, for example to Qwen2.5-3B on smaller GPUs. | `ai_news/llm.py`, `ai_news/rag/prompts.py` |
| **BAAI/bge-small-en-v1.5** | A small (33M parameter) embedding model that turns text into 384-number vectors | Embeds every title + abstract, and every search query, for meaning-based search. It is small enough to run on CPU, so the background collection needs no GPU. Queries get BGE's recommended retrieval prefix. | `ai_news/llm.py` (`load_embeddings`) |
| **BAAI/bge-reranker-base** + **BAAI/bge-reranker-v2-m3** | Two-stage Sentence-Transformers cross-encoder re-reranker + MMR diversity | Stage 1 (`bge-reranker-base`) scores the full RRF pool quickly; Stage 2 (`bge-reranker-v2-m3`, `max_length=1024`) re-reranks the top 40 candidates using the question and extracted intent; Stage 3 applies Maximal Marginal Relevance (MMR) over stored BGE embeddings so the top results are diverse and non-redundant. Stage 2 can be disabled via `RERANK_STAGE2_MODEL_ID=""`. | `ai_news/reranker.py`, `ai_news/rag/nodes.py` |
| **Transformers** | Hugging Face's library for loading and running models | Loads Qwen and its tokenizer and runs text generation. | `ai_news/llm.py` |
| **Accelerate** | Hugging Face's helper for placing models on devices | Used by transformers to load the large model efficiently onto the GPU. | (used by transformers) |
| **PyTorch** (`torch`) | The deep-learning framework all three models run on | Runs the neural networks, on the GPU in the Space and on CPU for the embeddings. | (used by all models) |
| **Sentence Transformers** | A library for embedding and cross-encoder models | Runs the BGE embedding model (through `HuggingFaceEmbeddings`) and the BGE reranker (`CrossEncoder`). | `ai_news/llm.py` |

### Search and ranking

| Component | What it is | What it does in this project | Where |
|---|---|---|---|
| **FAISS** (`faiss-cpu`) | Meta's library for fast similarity search over vectors | Stores one vector per item in an `IndexIDMap2(IndexFlatIP)`, which gives exact cosine similarity and lets items be added and removed by id. It finds the items closest in meaning to a query. The index is saved as `index.faiss` next to the data. | `ai_news/store.py` (`VectorIndex`) |
| **`rank-bm25`** | An implementation of BM25, the classic keyword-ranking formula used by search engines | Powers the search box on the Browse tab, and the keyword half of the assistant's search. It catches exact model names and acronyms that embeddings can blur. | `ai_news/store.py`, `ai_news/search.py`, `ai_news/text.py` |
| **Reciprocal Rank Fusion** | A simple method for merging several rankings (score = sum of 1 / (60 + rank)) | Combines the BM25 and FAISS results into one candidate list without having to calibrate their very different scores. | `ai_news/rag/nodes.py` (`retrieve`) |
| **Recency and popularity boost** | Our own scoring | After reranking, an item's relevance is scaled up a little for being recent (half-life of 30 days) and for Hugging Face upvotes, so among equally relevant items fresh and widely discussed work comes first. | `ai_news/rag/nodes.py` (`rerank`) |

### Data sources and ingestion

| Component | What it is | What it does in this project | Where |
|---|---|---|---|
| **arXiv API** + **arXiv RSS** | arXiv's free query API and its daily announcement feeds | Provide the newest papers in cs.AI, cs.CL, cs.LG, cs.CV, cs.MA, cs.IR and stat.ML. Queries go one category at a time with a 3-second pause, because larger queries get rate-limited. The API also powers the assistant's live search. | `ai_news/fetchers/arxiv.py` |
| **Hugging Face Daily Papers API** | The community-curated paper feed at huggingface.co/papers | Adds hand-picked papers and their upvotes, which feed the popularity boost. | `ai_news/fetchers/hf_papers.py` |
| **Blog RSS feeds** | Feeds from Hugging Face, Google Research, DeepMind, OpenAI, Microsoft Research, BAIR, NVIDIA, AWS and others | Cover announcements and explainers that never appear on arXiv. The list is in `config/sources.yaml`, and new feeds can be added there. | `ai_news/fetchers/rss.py` |
| **feedparser** | A robust RSS/Atom parser | Reads the arXiv and blog feeds, including dates and authors. | `ai_news/fetchers/` |
| **HTTPX** | A modern HTTP client | Downloads every source with timeouts and retries, and backs off politely on HTTP 429 or 503, honouring `Retry-After`. | `ai_news/fetchers/common.py` |
| **PyYAML** (`pyyaml`) | A YAML parser | Reads `config/sources.yaml`, the editable list of sources. | `ai_news/fetchers/__init__.py` |
| **pandas** + **PyArrow** | Data-frame and columnar-file libraries | Save and load the collection as `items.parquet`, a compact, fast file format. | `ai_news/store.py` |
| **Deduplication** | Our own logic | One canonical URL per item, so arXiv versions, PDF links and HF paper pages of the same paper merge into a single entry, keeping the highest upvote count. Items older than 180 days are pruned. | `ai_news/schema.py`, `ai_news/store.py` |

### Hosting, storage and automation

| Component | What it is | What it does in this project | Where |
|---|---|---|---|
| **Hugging Face Spaces** | Free hosting for ML web apps | Hosts the Gradio app. | `README.md` (Space settings) |
| **ZeroGPU** (`spaces`) | A free, shared GPU pool for Spaces | Lends the app a GPU only while `@spaces.GPU` code runs. Here that is one assistant answer, with 75 seconds reserved, and each visitor uses their own daily GPU quota. The GPU code runs in a separate process, so the app resets its locks after the fork and sends results back as simple messages. | `app.py`, `ai_news/assistant.py`, `ai_news/store.py` |
| **Hugging Face Dataset repo** | A free versioned file store on the Hub | Keeps the latest `items.parquet`, `index.faiss` and `meta.json` at `shanudengre82/ai-news-corpus`. A restarted Space downloads it in seconds instead of rebuilding everything. | `ai_news/store.py` (`pull` / `push`) |
| **`huggingface_hub`** + **`hf` CLI** | The Python client and command-line tool for the Hub | `snapshot_download` and `upload_folder` move the data to and from the dataset; the CLI uploads the code to the Space. | `ai_news/store.py`, `.github/workflows/` |
| **GitHub Actions** | Free CI/CD from GitHub | `sync-to-hf.yml` deploys the code to the Space on every push. `refresh-corpus.yml` collects new items weekly (Mondays 06:00 UTC) on a CPU runner and pushes them to the dataset. | `.github/workflows/` |
| **Refresh scheduler & weekly map cache** | Background thread + `atlas.json` 7-day cache | Pulls/fetches on a weekly schedule (`REFRESH_HOURS=168`) and caches the 3D research map for `MAP_REFRESH_DAYS=7` days on disk so restarts and live searches do not rebuild the graph unnecessarily. | `ai_news/scheduler.py`, `ai_news/atlas.py` |
| **Inference token optimizer & LRU cache** | Per-node token caps, heuristic fast-path, confidence-gated grading, digest reuse, and `QueryCache` | Cuts LLM tokens by ~55–75% per query: tight per-node `max_new_tokens` budgets, heuristic query parsing for concise single-turn questions, skipping LLM grading when ≥3 high-confidence cross-encoder matches exist, reusing compact digests in `generate`, and serving repeat/example queries from an in-memory PII-safe LRU cache with zero ZeroGPU usage. | `ai_news/rag/nodes.py`, `ai_news/cache.py`, `app.py` |

### Guardrails, PII checks and observability

| Component | What it is | What it does in this project | Where |
|---|---|---|---|
| **Guardrails & PII checker** | Our own deterministic, dependency-free safety layer | Runs on every Ask and Post-rewrite boundary. Detects and redacts PII/secrets (emails, phone numbers, SSNs, Luhn-validated credit cards, IPv4s, API keys/JWTs) before text reaches the LLM or traces; blocks prompt-injection overrides and unsafe requests while allowing AI-safety research queries; sanitizes scraped abstracts against indirect prompt injection; and validates inline `[n]` citations and URLs on output. | `ai_news/guardrails.py`, `ai_news/rag/nodes.py`, `app.py` |
| **Chat sessions** | Our own code, no dependencies | Counts questions and estimated tokens, decides when to warn and when to stop, builds the fixed-size memory for the model, and picks what a new chat may carry over. | `ai_news/session.py`, `ai_news/chat_view.py`, `ai_news/history.py` |
| **Users, warnings and blocks** | Our own code, with Gradio's Hugging Face sign-in | Identifies who asks, counts warnings, blocks after the last one, and keeps the list in a private Hugging Face dataset so a restart does not clear it. Every trace carries its user; the Traces tab and the unblock button work only for the owner. | `ai_news/users.py`, `app.py` |
| **Provider-agnostic observability** (optional **Langfuse**) | Pluggable tracing and RAG evaluation interface (`ObservabilityBackend`) | Completely skipped with zero overhead or imports when unconfigured (e.g. when `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` are missing or `OBSERVABILITY_BACKEND=none`). When enabled (optional `pip install "langfuse>=3.0"` or a custom registered backend), captures PII-redacted node snapshots, LangChain generations, and automated retrieval/answer quality scores (`retrieval_*`, `answer_*`, `guardrail_*`). | `ai_news/observability.py`, `ai_news/assistant.py`, `app.py` |

### Quality checks

| Component | What it is | What it does in this project | Where |
|---|---|---|---|
| **pytest** | Python's standard testing tool | Tests the parsers on saved feed samples, the warnings and blocks, the deduplication, search filters, the graph's routing (fake LLM), the error handling, the sieve and the fork safety. It also checks that this page names every dependency. | `tests/` |
| **Scripted dev app** | The real app with a made-up corpus and canned model replies | `scripts/dev_app.py` runs the whole interface with no downloads or GPU. The chat tests use it to check the limits, the follow-ups and the map's focus end to end. | `scripts/dev_app.py`, `tests/test_chat.py` |
| **`gradio_client`** | Gradio's Python client | `scripts/smoke_test.py` calls the running app or Space end to end: search and a full assistant answer. | `scripts/smoke_test.py` |
| **Playwright** | Browser automation (development only, not deployed) | Took screenshots at desktop and phone sizes in light and dark mode while the interface was being designed. | (local tooling) |

### Why these choices

- **Free and open.** Every model, library and service here is open source or has a free tier, so the
  project costs nothing to run.
- **Hybrid search.** BM25 finds exact terms, embeddings find related ideas, and the reranker reads both
  closely. Together they find better candidates than any one of them alone.
- **The LLM judges before it answers.** Grading each result first, and retrying when too few pass, keeps the
  answer grounded in sources that actually fit the question.
- **Trade-offs.** CPU embeddings keep collection free but slow, so a full refresh takes about 7–15 minutes on
  GitHub's runners. ZeroGPU is free but limited per visitor, so the assistant's GPU time is kept short;
  logged-in visitors get more. A 7B model gives good answers on the Space, while a 3B model is enough for
  local testing on a 12 GB GPU.
<!-- about:end -->

## Storage and refresh (free)
The corpus (`items.parquet`, `index.faiss`, `meta.json`) lives in a **Hugging Face Dataset repo**:
1. On startup the Space downloads it.
2. While the Space is awake, it refreshes every `REFRESH_HOURS` (168, a week, by default). In `fetch` mode it collects new items and pushes the result back; in `pull` mode it downloads the latest snapshot.
3. The **Sources** tab shows the health of each source. **Collect new papers now** there fetches every source right away, in either mode, and saves the result to the dataset. Only an admin who has signed in, with the button at the top of the page, sees this tab (`ADMIN_USERS` below says who is an admin). On your own machine it is always there.

## Configuration (Space secrets / variables)
| Name | Default | Purpose |
|---|---|---|
| `HF_TOKEN` (secret) | – | Write token, used to push corpus refreshes to the dataset repo. In `pull` mode too, to save papers collected on demand |
| `DATASET_REPO` | – | e.g. `your-name/ai-news-corpus` |
| `LLM_BACKEND` | `local` | `local` runs a transformers model in-process; `api` uses the HF Inference API (free credits) |
| `LLM_MODEL_ID` | `Qwen/Qwen2.5-7B-Instruct` | Any open chat model |
| `LOOKBACK_DAYS` | `30` | How many days of history a refresh fetches |
| `REFRESH_MODE` | `fetch` | `fetch`: the Space fetches the feeds itself. `pull`: it only downloads the snapshot that the GitHub Action pushes |
| `REFRESH_HOURS` | `168` | How often to fetch or pull in hours (`168` = weekly); `0` turns it off |
| `MAP_REFRESH_DAYS` | `7` | Days to cache the 3D research map (`atlas.json`) before rebuilding (weekly by default) |
| `FAST_ANALYZE` | `true` | Use fast heuristic parsing for simple single-turn queries to save 1 LLM call |
| `GRADE_TOP` | `6` | Maximum candidates reviewed by the LLM judge / passed to generation |
| `GRADE_SKIP_THRESHOLD` | `0.75` | Auto-accept matches above this cross-encoder score and skip LLM grading when ≥3 qualify |
| `QUERY_CACHE_SIZE` | `64` | In-memory PII-safe LRU cache entries for repeat/example queries (`0` disables) |
| `GUARDRAILS_ENABLED` | `true` | Enable input/output guardrails, indirect prompt-injection sanitization and PII checks |
| `GUARDRAILS_PII_MODE` | `redact` | `redact`: mask detected PII and continue; `block`: refuse requests containing PII |
| `LOGIN_REQUIRED` | on in a Space, else off | Asking and AI rewrites need a Hugging Face sign-in (`hf_oauth: true` in this file's header). Off locally: you are `local`, with owner rights |
| `ADMIN_USERS` | the Space's owner | Comma-separated Hugging Face usernames that can see the Post and Sources tabs and the traces, unblock users and collect papers on demand. Set it if an organization owns the Space |
| `MAX_WARNINGS` | `3` | Attempts to break the system before a user is blocked |
| `USERS_REPO` | – | **Private** dataset that keeps warnings and blocks, e.g. `your-name/ai-news-users`; created on first use, needs `HF_TOKEN` with write access. Without it a restart clears them |
| `CHAT_MAX_TURNS` | `12` | Questions per chat before a new one is needed |
| `CHAT_MAX_TOKENS` | `6000` | Estimated tokens per chat (characters / 4); whichever limit comes first ends it |
| `CHAT_WARN_AT` | `0.75` | Share of the questions after which the chat warns that it is getting long |
| `CHAT_MEMORY_TOKENS` | `900` | Most the model is shown of the earlier conversation |
| `RERANK_STAGE2_MODEL_ID` | `BAAI/bge-reranker-v2-m3` | Stage-2 fine cross-encoder re-reranker; set to `""` or `none` to run Stage 1 only |
| `RERANK_STAGE1_TOP_K` | `40` | Number of Stage-1 candidates passed to the Stage-2 fine re-reranker |
| `RERANK_MMR_LAMBDA` | `0.85` | MMR diversity balance (`1.0` = pure relevance, lower = more diversity) |
| `OBSERVABILITY_BACKEND` | `auto` | `auto` (skip if no backend keys set), `none`, `langfuse`, or a registered custom backend |
| `LANGFUSE_PUBLIC_KEY` (secret) | – | Optional Langfuse public key (requires `pip install "langfuse>=3.0"`; skipped when unset) |
| `LANGFUSE_SECRET_KEY` (secret) | – | Optional Langfuse secret key (skipped when unset) |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse server URL (cloud or self-hosted) |
| `LANGFUSE_ENABLED` | auto | Set to `false` to disable Langfuse even when keys are present |

## Run locally
```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install gradio spaces huggingface_hub -r requirements.txt pytest
pytest -q
python scripts/build_corpus.py --days 14 --no-push      # build the local corpus in ./data
# A small model fits a 12 GB GPU; on CPU-only machines use LLM_BACKEND=api with HF_TOKEN set.
LLM_MODEL_ID=Qwen/Qwen2.5-3B-Instruct REFRESH_HOURS=0 python app.py
# Or work on the interface with a sample corpus and scripted answers: no models, corpus or token needed.
python scripts/dev_app.py
# The same with a made-up signed-in user who is also the owner, to try warnings, blocks and the tabs only the owner sees:
DEV_USER=ana ADMIN_USERS=ana python scripts/dev_app.py
```

## Deploy with GitHub Actions (free)
```
GitHub (push to main) ──► sync-to-hf.yml     ──► HF Space shanudengre82/ai-news-navigator (ZeroGPU)
GitHub (weekly)       ──► refresh-corpus.yml ──► HF Dataset shanudengre82/ai-news-corpus ──► Space pulls it
```
A free account can host Gradio Spaces only on **ZeroGPU**: up to 2 Spaces, and the account needs a verified email and must be older than 30 days.

**One-time setup**
1. **GitHub repo:** go to **Settings → Secrets and variables → Actions**.
   - Add the secret `HF_TOKEN`: a Hugging Face **write** token from https://huggingface.co/settings/tokens.
   - Optionally add the variables `HF_SPACE` and `DATASET_REPO`. The workflows default to the names above.
2. **HF Space:** go to **Settings → Variables and secrets** and add these variables:
   - `DATASET_REPO=shanudengre82/ai-news-corpus`
   - `REFRESH_MODE=pull`
   - `REFRESH_HOURS=1`

   - `USERS_REPO=shanudengre82/ai-news-users` (warnings and blocks; the app creates it as a private dataset)

   Add the secret `HF_TOKEN`, a token with write access to both datasets: `USERS_REPO` needs it, and so do collecting papers on demand and a private corpus dataset. Under **Settings → Hardware**, check that the hardware is **ZeroGPU**.
3. Seed the data: on GitHub, open **Actions → Refresh corpus → Run workflow** (about 15–20 minutes).
4. Push to `main`, or run **Actions → Sync to Hugging Face Space** by hand. The Space rebuilds with the new code.

**What each workflow does**
- `sync-to-hf.yml`: on every push to `main`, it uploads the code to the Space with `hf upload`. `tests/`, `data/` and `.github/` are not uploaded.
- `refresh-corpus.yml`: every Monday at 06:00 UTC, it fetches all sources on a CPU runner and embeds only the new items. It then pushes `items.parquet`, `index.faiss` and `meta.json` to the dataset. The Space picks up the new snapshot within `REFRESH_HOURS`.

**Without GitHub**
```bash
hf auth login
python scripts/build_corpus.py --days 30 --dataset-repo <you>/ai-news-corpus
hf upload <you>/ai-news-navigator . --repo-type space \
   --exclude ".venv/**" --exclude "data/**" --exclude "**/__pycache__/**" --exclude "tests/**"
```
The app also runs as an **MCP server** (`/gradio_api/mcp/sse`), so agents can call its search and assistant tools directly.
