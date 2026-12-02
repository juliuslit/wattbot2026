# WattBot 2026

This repository holds my entry to the WattBot 2026 competition on Kaggle. The task is to answer questions about the energy, water and carbon footprint of AI from a corpus of 122 documents. For every question the pipeline returns a short value, the ids of the documents it relied on, a verbatim quote and an explanation, or `is_blank` when the corpus does not answer the question.

`WRITEUP.md` describes the approach and the three submitted files. This file explains what is in the repository and how to run it.

## What is here

| Path | Contents |
|---|---|
| `scripts/` | The pipeline, from downloading the PDFs to the final submission file. Each script starts with a docstring that says what it does and how to call it. |
| `kaggle_gpu/` | Two small scripts that run the embedding and reranking models on a Kaggle GPU notebook, and the shell scripts that drive them. |
| `data/raw/` | The competition files as downloaded from Kaggle. |
| `data/text/pymupdf4llm/` | The extracted text of the 122 documents, one file each. |
| `data/figures/` | The output of the vision pass: one JSON file per page read and per figure or table item read, plus the completeness checks. |
| `data/chunks/` | The text chunks (`fixed.jsonl`), the two figure libraries (`figures_v3.jsonl`, `figures_v5.jsonl`) and the merged indexes (`merged_v3.jsonl`, `merged_v5.jsonl`). |
| `data/index/` | The chunk id list of each index. The embedding matrices are not committed; `scripts/embed_bge_m3.py` rebuilds them. |
| `data/retrieval/` | The precomputed reranker scores for every question and index. |
| `data/eval/` | The 30 control questions, the list of 73 hard practice questions used to judge prompt changes, and the hand readings used to score the vision pilot. |
| `data/runs/` | Every model pass behind the three submitted files: the reader passes with their raw output, the vote results, the judge outputs and the final files. |

## Models

| Role | Model | Script |
|---|---|---|
| Reader, which writes every answer | `claude-haiku-5-5`, effort high | `scripts/generate.py` |
| Embeddings, dense and sparse | `BAAI/bge-m3` | `scripts/embed_bge_m3.py` |
| Reranker | `BAAI/bge-reranker-v2-m3` | `scripts/rerank_cache.py`, `scripts/rerank_merge.py`, `scripts/rerank_remote.py` |
| Vision pass, which reads every figure and table page | `claude-haiku-5-5` | `scripts/vision_pass.py` |
| Judge, which re-answers the routed questions | `claude-opus-5-5`, effort high | `scripts/judge.py` |
| Lexical search | BM25 (`rank_bm25`) | `scripts/retrieve.py` |

## Setup

```
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
export ANTHROPIC_API_KEY=...      # needed by the reader, the vision pass and the judge
```

Run this check once. It must print 1.000:

```
.venv/bin/python -I data/raw/Score.py data/raw/train_QA.csv data/raw/train_QA.csv
```

## Reproducing the three submitted files

The last two steps of the pipeline, the vote and the range guard, make no model calls. They can be reproduced exactly from the committed reader and judge outputs. For the 0.939 file:

```
.venv/bin/python scripts/vote.py --runs test_V3_run1 test_V3_run2 test_V3_run3 --disagree
.venv/bin/python scripts/vote.py --runs test_V3_run{1,2,3} test_V3_extra{1,2,3,4,5} --out test_vote_adaptive_V3
.venv/bin/python scripts/range_guard.py --run test_V3judge --out test_V3judge_rg
```

For the 0.936 file:

```
.venv/bin/python scripts/vote.py --runs test_V5layoutD2_run1 test_V5layoutD2_run2 test_V5layoutD2_run3 --disagree
.venv/bin/python scripts/vote.py --runs test_V5layoutD2_run{1,2,3} test_V5layoutD2_extra{1,2,3,4,5} --out test_vote_adaptive_V5layoutD2
.venv/bin/python scripts/range_guard.py --run test_V5layoutD2judge --out test_V5layoutD2judge_rg
```

For the 0.931 file:

```
.venv/bin/python scripts/vote.py --runs test_V5_run1 test_V5_run2 test_V5_run3 --disagree
.venv/bin/python scripts/vote.py --runs test_V5_run{1,2,3} test_V5_extra{1,2,3,4,5} --out test_vote_adaptive_V5
.venv/bin/python scripts/range_guard.py --run test_V5judge --out test_V5judge_rg
```

The outputs match the committed files byte for byte. The full commands that produced each file, including the reader and judge passes, are in the "How to verify" section of `WRITEUP.md`, one block per file.

## Rebuilding everything from scratch

The steps below rebuild the pipeline from the PDFs. The steps marked (paid) call a hosted model. Every intermediate file is committed, so a reader can start at any step.

1. **Download the PDFs.** `scripts/fetch_corpus.py` reads the URLs in `data/raw/metadata.csv` and saves the files to `data/corpus/`. One publisher refuses scripted downloads, so `agl2025.pdf` has to be downloaded by hand from its URL and saved under that name.
2. **Extract the text.** The working text in `data/text/pymupdf4llm/` is the output of `pymupdf4llm.to_markdown` for each PDF. It is committed.
3. **Cut the text into chunks.** `scripts/chunk_corpus.py fixed` writes `data/chunks/fixed.jsonl`, with windows of 400 tokens and an overlap of 80.
4. **Read the figures and tables (paid).** `scripts/vision_pass.py` renders every page, asks the vision model to list the figures and tables on it, and then reads each item from a 300 dpi crop. `scripts/vision_checks.py` runs the completeness checks and writes `data/figures/checks_haiku_v2_items.csv`. The outputs of both are committed.
5. **Build the figure libraries.** `scripts/build_vision_units.py --out data/chunks/figures_v3.jsonl` builds the v3 library, and `scripts/build_vision_units.py --two-units --out data/chunks/figures_v5.jsonl` builds the v5 library. Both files are committed.
6. **Embed.** `scripts/embed_bge_m3.py fixed figures_v3 figures_v5` writes the dense and sparse matrices to `data/index/` and embeds every question once. On an 8 GB laptop this takes several hours. `scripts/embed_remote.py pack figures_v5` followed by `kaggle_gpu/run_embed_remote.sh figures_v5` does the same work on a Kaggle GPU, which is how the v5 library was embedded.
7. **Merge the indexes.** `scripts/build_merged_index.py merged_v3 fixed figures_v3` and `scripts/build_merged_index.py merged_v5 fixed figures_v5` concatenate the text and figure indexes.
8. **Score the reranker.** `scripts/rerank_cache.py` scores the text index, and `scripts/rerank_merge.py 100 merged_v3` extends the scores to the v3 merged index. The v5 caches were scored on a Kaggle GPU: `scripts/rerank_remote.py pack merged_v5` followed by `kaggle_gpu/run_remote.sh merged_v5` builds the 100-candidate cache, and `scripts/rerank_remote.py pack merged_v5 merged_v5 200 merged_v5_c200` followed by `kaggle_gpu/run_remote.sh merged_v5_c200` builds the 200-candidate cache that the final files use. All caches are committed.
9. **Add the control questions.** `scripts/prepare_controls.py` appends the 30 control questions to the query embeddings and to the reranker caches. The committed caches already contain them.
10. **Answer (paid).** `scripts/generate.py` runs the reader, `scripts/vote.py` combines the passes, `scripts/judge.py` runs the judge, and `scripts/range_guard.py` is the last step. The exact flags are in `WRITEUP.md`.

## Data and license

`data/raw/` holds the competition's own files exactly as downloaded from Kaggle: `train_QA.csv`, `test_Q.csv`, `metadata.csv`, `Score.py`, `WRITEUP_TEMPLATE.md` and `CONTRIBUTE_QUESTIONS.md`. They are the work of the WattBot 2026 organizers (UW-Madison ML Marathon, https://www.kaggle.com/competitions/WattBot2026) and are redistributed unchanged under their license, Creative Commons Attribution-NonCommercial 4.0 International (https://creativecommons.org/licenses/by-nc/4.0/). The 122 source documents are not committed; `metadata.csv` lists their URLs. Everything else in this repository is my own work and is shared for non-commercial use.

## Rules I kept

I never edited a submission file by hand. The reader never saw a practice answer, except in the 0.936 file, where the practice questions serve as labelled examples. A practice question never sees itself there, and the example ids are logged for every row.

## A note on the history

I developed the pipeline in a separate repository with a long commit history and hundreds of experiment runs. This repository is a clean copy of the parts that matter for the three submitted files. The scripts are the latest versions. They are exactly the code that produced the 0.936 file, which was made last. The 0.939 and 0.931 files were made two days earlier by the same scripts in a slightly older state. The only difference in the prompts they built is one example in the rules, as `WRITEUP.md` explains. The range guard, the last step on all three files, is the same script in all three cases. I tidied the comments and help texts of the scripts for this copy without changing any code.
