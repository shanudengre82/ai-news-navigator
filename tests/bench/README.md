# Model bench

Compare Hugging Face models for each step of the pipeline on your own machine, then pick the best one for the Space.

This is for local development only. It lives under `tests/`, which the GitHub workflow never uploads to Hugging Face.

## Set up

You need Python 3.12, the version the Space uses. From the project folder, in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install gradio spaces huggingface_hub -r requirements.txt pytest
python tests/bench/run.py check
```

With an NVIDIA GPU, install the CUDA build of PyTorch first (see pytorch.org), or embedders and rerankers run on the CPU.

Answer models run in [Ollama](https://ollama.com). Download the current model and the ones you want to compare it with:

```powershell
ollama pull qwen2.5:7b
ollama pull qwen3.5:4b
ollama pull granite4.2:3b
```

If Ollama runs on another machine, set `OLLAMA_HOST`, for example `http://192.168.1.20:11434`. For gated models (such as
EmbeddingGemma), accept the terms on huggingface.co and set `HF_TOKEN`.

## Use it

In the browser:

```powershell
python tests/bench/run.py ui
```

Or from the command line:

```powershell
python tests/bench/run.py models                        # the shortlist for each step
python tests/bench/run.py discover --step rerank        # search Hugging Face for more
python tests/bench/run.py run --stage all --quick       # a first pass on about 10 questions
python tests/bench/run.py run --stage rerank            # one stage, all questions
python tests/bench/run.py run --stage generate --models Qwen/Qwen3.5-4B ibm-granite/granite-4.2-3b
python tests/bench/run.py compare                       # leaderboards and a recommendation
```

Then try the winners together, against the current setup:

```powershell
python tests/bench/run.py run --stage e2e --rerank cross-encoder/ettin-reranker-32m-v1 --generate Qwen/Qwen3.5-4B
```

You can stop a run at any time. Finished questions are saved in `data/bench/`, and the next run carries on from there.

## The four stages

| Stage | What is tested | Fixed input | Main score |
|---|---|---|---|
| `retrieve` | Embedding models, alone and combined with keyword search | The golden corpus | nDCG@10 |
| `rerank` | Rerankers, alone or two in a row (`first+second`) | The same candidates for every model | nDCG@10 |
| `generate` | Answer models, on the app's four prompts | The same labelled sources | Quality |
| `e2e` | A full combination, through the real graph. Live arXiv search is switched off | Nothing | Quality |

What the scores mean:

- **ndcg10:** are the best items at the top? 1 is perfect.
- **recall10 / recall50:** the share of relevant items found in the first 10 / 50. The app passes only 10 on to the
  reranker (`MAX_RETRIEVED_POSTS`), so a big gap between the two means good items are lost before reranking.
- **judge_acc:** how often the model's keep/drop decision matches the labels.
- **key_points:** the share of expected facts the answer mentions.
- **json_ok / cite_valid / format_ok:** did it follow the prompts?
- **gap_ok:** for questions the corpus can't answer, does the model say so instead of making something up?
- **quality:** a weighted mix of these. The weights are in `WEIGHTS` in `stages.py`.

The leaderboard compares every model with the Space's current setup on the same questions. If the 95% interval includes
zero, the difference may be chance, and it says "no clear difference".

## Before you switch the Space

- **Speed here is not speed on the Space.** Compare models with each other, not with the Space's 60-second limit.
- **Ollama's default models are compressed to 4 bits**; the Space runs full weights. The order of models should mostly
  hold, the exact scores may not.
- **Some models are published in half precision**, which can be many times slower on a CPU. The bench loads everything at
  full precision on CPU. The app doesn't, so a model that runs on the Space's CPU may need `dtype=torch.float32` there.
- **Changing the reranker** means changing `MIN_RELEVANCE` and `GRADE_SKIP_THRESHOLD` too. Each reranker scores on its own
  scale. `compare` suggests values.
- **Changing the embedding model** means re-embedding the whole corpus, in the GitHub refresh job as well.

## The golden set

- `golden/corpus.jsonl`: real papers and posts, frozen. Dates are stored as ages, so "this week" keeps working.
- `golden/questions.jsonl`: the questions, with relevance labels (3 exact, 2 relevant, 1 loosely related, 0 off-topic) and
  the facts a good answer should mention.

The labels were written by Claude from titles and abstracts, not by a panel of experts. Look through them in the
**Golden set** tab and correct what you disagree with. `split` separates the questions that tune reranker thresholds
(`dev`) from those that check them (`test`).

To add questions, see `build_golden.py`. After any edit, run `python tests/bench/run.py check`. Editing the golden set
starts a new set of results, because old scores no longer compare.

To add models to the shortlist, edit `models.yaml`.
