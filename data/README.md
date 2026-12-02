# data/

| Folder | Contents | Produced by |
|---|---|---|
| `raw/` | The competition files as downloaded from Kaggle: the practice questions with answers, the test questions, the document list, the scorer and the organizers' notes. | Kaggle |
| `text/pymupdf4llm/` | The extracted text of each of the 122 documents, one file per document. | `pymupdf4llm.to_markdown` on each PDF |
| `figures/` | The output of the vision pass: one JSON file per page read (`pages_haiku_v2/`) and per figure or table item read from its crop (`items_haiku_v2/`), plus the completeness checks. | `scripts/vision_pass.py`, `scripts/vision_checks.py` |
| `chunks/` | The text chunks, the two figure libraries and the two merged indexes, one chunk per line. | `scripts/chunk_corpus.py`, `scripts/build_vision_units.py`, `scripts/build_merged_index.py` |
| `index/` | The chunk id list of each index. The dense and sparse matrices are not committed. | `scripts/embed_bge_m3.py` |
| `retrieval/` | The precomputed reranker scores for every question, one file per index. | `scripts/rerank_cache.py`, `scripts/rerank_merge.py`, `scripts/rerank_remote.py` |
| `eval/devset/` | The 30 control questions that the corpus cannot answer, and the ids of the 73 hard practice questions. | written by hand |
| `eval/figures/` | The hand readings of four figure pages that the vision pilot was scored against. | written by hand |
| `runs/` | One folder per model pass or derived file. Reader passes hold `submission.csv` and `raw.jsonl`; judge runs hold `judge.jsonl`; range-guarded files hold `range_guard.txt`. | `scripts/generate.py`, `scripts/vote.py`, `scripts/judge.py`, `scripts/range_guard.py` |

The folder `corpus/` is not committed. `scripts/fetch_corpus.py` fills it with one PDF per document.
