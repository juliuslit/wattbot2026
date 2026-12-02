# WattBot 2026 writeup

I entered WattBot 2026 on my own. This report describes the pipeline behind my three selected submissions, what I tried on the way, and how a reader can check the results from this repository.

## Submission card

```nix
code_url: https://github.com/juliuslit/wattbot2026/tree/v1.0-submission
writeup_url: https://github.com/juliuslit/wattbot2026/blob/v1.0-submission/WRITEUP.md
generation_model: claude-haiku-5-5 (effort high)      # the reader; it writes every answer
embedding_model: BAAI/bge-m3 (dense and sparse)       # builds the index, together with BM25
reranker_model: BAAI/bge-reranker-v2-m3               # cross-encoder over the top 100 or 200 candidates
other_models: claude-haiku-5-5 (vision pass that turns every figure and table page into text units); claude-opus-5-5 (judge, effort high, re-answers the questions routed to it)
leaderboard_score: 0.939                               # best of the three selected files; the other two score 0.936 and 0.931
external_data: none                                    # no fine-tuning; one of the three files shows practice questions as few-shot examples (see below)
hardware: MacBook with 8 GB of memory; a Kaggle T4 notebook for the embeddings and reranker scores of the v5 library; Anthropic API for the reader, the vision pass and the judge
cost_estimate: about 20 USD per final file (reader passes 4 USD, judge 15 USD)
wall_clock: about 30 minutes per final file (three reader passes of 7 minutes, five short extra passes, a judge pass of 2 minutes)
```

### The three selected files

| Public score | Submitted file | Reader prompt | Figure library | Judged file it was made from |
|---|---|---|---|---|
| 0.939 | `data/runs/test_V3judge_rg/submission.csv` | original | v3 | `test_V3judge` |
| 0.936 | `data/runs/test_V5layoutD2judge_rg/submission.csv` | revised layout with practice-question examples | v5 | `test_V5layoutD2judge` |
| 0.931 | `data/runs/test_V5judge_rg/submission.csv` | original | v5 | `test_V5judge` |

All three files were made the same way. The reader answers every question three times. Five more passes are run on the questions where the three answers disagree. A majority vote combines all passes. A judge model re-answers the questions that show a sign of trouble. A last deterministic step, the range guard, fixes one formatting problem. Every reader pass, vote result, judge output and final file is committed under `data/runs/`.

## Approach

### Retrieval

I downloaded the 122 PDFs listed in `metadata.csv` and extracted their text with pymupdf4llm. The text is cut into windows of 400 tokens with an overlap of 80 tokens, which gives 6,601 text chunks.

Figures and tables needed separate treatment, because many questions ask for a number that is printed only in a chart or a table. A vision pass reads every page that holds a figure or a table. The page is rendered at 200 dpi and the model lists what is on it. Each listed item is then cut out at 300 dpi and read again on its own, and that second reading gives the values of record. The outputs of this pass are committed under `data/figures/`. From them I build text units for retrieval: one unit per chart panel, one per table (long tables are split into row groups), one per map or diagram. In the v3 library each chart is one unit with its values first. In the v5 library each chart has two units, a description and a list of values, so that neither is cut to fit the token limit, and the retriever pulls the twin unit along whenever one of the pair is retrieved. Both libraries live in `data/chunks/`.

Text chunks and figure units share one index. The first stage fuses three rankings with reciprocal rank fusion: dense bge-m3 vectors, sparse bge-m3 weights and BM25. A cross-encoder, bge-reranker-v2-m3, then scores the top candidates (100 for the v3 library, 200 for v5), and the final order fuses the first-stage order with the reranker order. These scores are computed once for every question and committed under `data/retrieval/`. The reader sees the top 40 chunks, sorted back into document order. With the v5 library at most 12 of the 40 are figure units.

### Generation

The reader is Claude Haiku 5.5 with the effort setting at high. It receives the passages and a fixed set of rules, and it returns a structured answer with five fields: a sentence, the bare value, the ids of the papers it relied on, a verbatim quote and an explanation. The rules say how to write numbers, True/False answers, named things and ranges, and they say that `is_blank` is the right answer when the passages do not contain what is needed.

If the first answer is blank, a retry sends the full text of the five top-ranked papers, plus up to three papers that the first explanation named, within a budget of about 120,000 tokens. Long papers are sent as the sections around their retrieved passages. A hedge guard turns an answer into a blank when its own explanation says that the figure is for a different year or scope than the question asks.

The 0.936 file uses a revised prompt. The unit line for term questions reads "Expected unit: none" instead of the literal `is_blank`. A converter writes answers such as "1.25T" or "772 billion" as digits. The rules are placed after the passages, every block is wrapped in an XML tag, and the quote comes first in the answer form. Finally, each question is shown the four most similar practice questions with their answers and source notes, plus the nearest practice question whose answer is blank. The examples come only from the 245 practice questions, never from the test set. A practice question never sees itself, and the example ids are logged for every row in `raw.jsonl`.

### Vote and judge

Two runs of the same configuration disagree on about 35 of the 317 test questions, so a single pass leaves a lot to chance. Each final file is a majority vote over three full passes and five extra passes on the disagreements (`scripts/vote.py`). A value wins over a blank only when at least two passes agree on it. The citations of the agreeing passes are merged.

After the vote, `scripts/judge.py` sends a question to Claude Opus 5.5 when any of four triggers fires: the passes disagreed, an explanation contains arithmetic, a pass was blank while its explanation named a paper, or the hedge guard fired. The judge sees the same 40 passages, the retry documents where an answer came from the retry, and every pass's answer with its quote and reasoning. It works under the same rules as the reader, plus an instruction to keep, correct or blank the answer. It was routed 119, 117 and 103 questions in the three files and changed 9, 7 and 6 answers.

### The range guard

The official scorer accepts a submitted range only when both ends match the key's range, but it accepts a single number that falls inside a key range. A range that the model estimates from a chart therefore scores zero even when it contains the right value. The last step of the pipeline, `scripts/range_guard.py`, keeps a range answer only when both end points are printed in the quoted passage, and otherwise replaces it with its midpoint. Before I adopted it, I ran it over every stored practice run. It left 783 printed ranges alone and changed 269 estimated ranges without changing a single score. On the three final files it changed q030 and q091 in every file and q561 in the 0.936 file. This also matches the organizers' convention: both end points when the source states a range, one number when the key is a tolerance band around a derived answer.

### What I tried that did not work

The first figure library was built from page descriptions written by Gemini 2.5 Flash and Pro. A probe on four test questions showed that those descriptions misread several charts by a factor of three, so I rebuilt the library with the two-stage vision pass described above.

I tested prompt changes one at a time on a fixed scorecard: two practice runs and two runs on thirty control questions, which are plausible questions that the corpus cannot answer. A change was adopted only if it fixed at least two more of the 73 hardest practice questions than it broke, and no control question gained an answer. Several ideas failed that test. A paragraph telling the model how to derive multi-step answers made it refuse one agreed answer and re-round another. A yes/no "exact scope match" box blanked right answers about once in fifty. Sending the chart image itself at answer time changed nothing, because the stored readings already matched what the model saw in the image. A cap of eight figure units in the window lost a figure that the answer needed. Moving the question to the end without the rest of the layout change broke four precise answers. An early single pass with Claude Sonnet 5.5 scored 0.901, no better than Haiku on the same retrieval and several times the price, so the budget went into extra Haiku passes and the judge instead.

## Knowing when not to answer

The rules tell the reader that `is_blank` is a valid answer and when to use it. A blank becomes final only after the retry has re-read the full documents. The hedge guard converts a hedged value into a blank. The thirty control questions ride along with every scorecard run, and a change that made the model answer one of them was rejected. In the vote, a value replaces a blank only when two passes agree. The judge receives every blank whose explanation names a paper. In the 0.936 file the examples always include a practice question whose answer is blank, so the model keeps seeing that a blank is a legitimate answer. The final files have 25, 21 and 23 blanks out of 317 questions.

## Handling sources that disagree

The rules ask for the figure that matches the exact scope of the question, meaning the same year, country, hardware and metric, at the precision the source gives. When the corpus restates a number in several places, the quote field forces the model to commit to one passage, and the judge sees every competing answer next to its quote.

Two cases shaped the design. One table prints "Energy (MkWh)". The old figure description had paraphrased it as MWh. The judge read MkWh as thousand kWh and corrected 40,000,000 to 40,000, which agrees with the paper's GPU hours. The xia2024 paper on fine-tuning breaks the same runs down twice, by training stage in Fig. 4 and by model layer in Fig. 5, and the two breakdowns do not add up to the same totals. The practice key read its question from Fig. 5, and the examples in the 0.936 file carried that convention to the related test questions.

The pipeline never merges two conflicting numbers into one. It picks one and says which one it picked. It also does not rank sources by venue. Nothing in the reader's or judge's rules mentions peer review, and the `peer_reviewed` and `venue_evidence` columns of `metadata.csv` are not shown to the model, which sees each passage's document id, title and year. A company's reported figure is cited as that company's figure, with the report as its source. In the 0.936 file the eight corporate reports are cited 50 times, preprints 176 times and peer-reviewed papers 87 times.

## Citations

The reader may cite only papers whose passages it was shown, and every id is checked against `metadata.csv`. The vote merges the citations of the passes that agreed on the winning value, which trades a little precision for recall on questions that span two papers. The judge may drop a citation it finds unsupported. An answer from the retry cites the document it was actually read from. I did not build a separate citation step.

## What I would do with another week

I would finish the judge's restraint rule, because it still rewords several answers that it marks as "keep". I would test the few-shot examples on the v3 library, to separate the effect of the prompt from the effect of the library. And I would make the range guard unnecessary by teaching the reader and the judge to write a chart estimate as one number in the first place.

## Notes for the organizers

These are the questions where I believe the key is ambiguous or sensitive to format. For q561 and q567, the stage totals in Fig. 4 and the layer totals in Fig. 5 of xia2024 differ by 30 percent. For q030 and q091, the quantity is derived from a printed range, so a band and its midpoint are equally defensible answers. For q130, the EPA smartphone-charge figure appears twice in luccioni2024, as 0.022 kWh for the current value and 0.012 kWh for the value before 2024. For q017, the answer could be "Mason" or "Mason County". For q453, the answer is a four-item list, and the text match depends on the separator. For q127, the global average PUE appears as 1.59 and 1.58 for different years, and the question gives no year.

## How to verify

This repository holds everything a re-run needs except the PDFs and the embedding matrices. `scripts/fetch_corpus.py` downloads the PDFs from the URLs in `metadata.csv`, and `scripts/embed_bge_m3.py` rebuilds the matrices from the committed chunk files. The README gives the full build order.

Each file was produced by the commands below, run from the repository root with the virtual environment active. Every file goes through the same seven steps: three full reader passes, the list of questions on which they disagree, five extra passes on those questions, the vote, the judge, and the range guard. The reader and judge steps call the model and cost money. The other steps make no model calls, so a reader can run them as they stand against the committed passes; their outputs match the committed files byte for byte. Adding `--dry-run` to a judge command prints its routing (119, 117 and 103 questions for the three files) without calling the model. In zsh, write `${=FLAGS}` instead of `$FLAGS`, otherwise the flags are passed as one argument.

### The 0.939 file: `data/runs/test_V3judge_rg/submission.csv`

```
FLAGS="--strategy merged_v3 --rerank --k 40 --model claude-haiku-5-5 --effort high --retry-docs 5 --retry-sections 1 \
  --retry-named 3 --hedge-blank --length-retry --figures 3 --figures-retry-only --figures-strategy figures_v3 --workers 3"
for i in 1 2 3; do python scripts/generate.py --split test $FLAGS --tag test_V3_run$i; done
IDS=$(python scripts/vote.py --runs test_V3_run1 test_V3_run2 test_V3_run3 --disagree | tail -1)
for i in 1 2 3 4 5; do python scripts/generate.py --split test $FLAGS --ids $IDS --tag test_V3_extra$i; done
python scripts/vote.py --runs test_V3_run{1,2,3} test_V3_extra{1,2,3,4,5} --out test_vote_adaptive_V3
python scripts/judge.py --split test --base test_V3_run1 test_V3_run2 test_V3_run3 --out-base test_vote_adaptive_V3 \
  --strategy merged_v3 --rerank --k 40 --tag test_V3judge
python scripts/range_guard.py --run test_V3judge --out test_V3judge_rg
```

### The 0.936 file: `data/runs/test_V5layoutD2judge_rg/submission.csv`

```
FLAGS="--strategy merged_v5 --rerank --k 40 --model claude-haiku-5-5 --effort high --retry-docs 5 --retry-sections 1 \
  --retry-named 3 --hedge-blank --length-retry --figures 3 --figures-retry-only --figures-strategy figures_v5 \
  --rerank-name merged_v5_c200 --twins --max-figs 12 \
  --unit-line --number-format --rules-last --xml-tags --quote-first --examples D2 --workers 3"
for i in 1 2 3; do python scripts/generate.py --split test $FLAGS --tag test_V5layoutD2_run$i; done
IDS=$(python scripts/vote.py --runs test_V5layoutD2_run1 test_V5layoutD2_run2 test_V5layoutD2_run3 --disagree | tail -1)
for i in 1 2 3 4 5; do python scripts/generate.py --split test $FLAGS --ids $IDS --tag test_V5layoutD2_extra$i; done
python scripts/vote.py --runs test_V5layoutD2_run{1,2,3} test_V5layoutD2_extra{1,2,3,4,5} --out test_vote_adaptive_V5layoutD2
python scripts/judge.py --split test --base test_V5layoutD2_run1 test_V5layoutD2_run2 test_V5layoutD2_run3 \
  --out-base test_vote_adaptive_V5layoutD2 --strategy merged_v5 --rerank --k 40 --rerank-name merged_v5_c200 --twins --max-figs 12 \
  --unit-line --number-format --rules-last --xml-tags --quote-first --examples D2 --tag test_V5layoutD2judge
python scripts/range_guard.py --run test_V5layoutD2judge --out test_V5layoutD2judge_rg
```

### The 0.931 file: `data/runs/test_V5judge_rg/submission.csv`

```
FLAGS="--strategy merged_v5 --rerank --k 40 --model claude-haiku-5-5 --effort high --retry-docs 5 --retry-sections 1 \
  --retry-named 3 --hedge-blank --length-retry --figures 3 --figures-retry-only --figures-strategy figures_v5 \
  --rerank-name merged_v5_c200 --twins --max-figs 12 --workers 3"
for i in 1 2 3; do python scripts/generate.py --split test $FLAGS --tag test_V5_run$i; done
IDS=$(python scripts/vote.py --runs test_V5_run1 test_V5_run2 test_V5_run3 --disagree | tail -1)
for i in 1 2 3 4 5; do python scripts/generate.py --split test $FLAGS --ids $IDS --tag test_V5_extra$i; done
python scripts/vote.py --runs test_V5_run{1,2,3} test_V5_extra{1,2,3,4,5} --out test_vote_adaptive_V5
python scripts/judge.py --split test --base test_V5_run1 test_V5_run2 test_V5_run3 --out-base test_vote_adaptive_V5 \
  --strategy merged_v5 --rerank --k 40 --rerank-name merged_v5_c200 --twins --max-figs 12 --tag test_V5judge
python scripts/range_guard.py --run test_V5judge --out test_V5judge_rg
```

The three files differ in two places only. The 0.939 file uses the v3 figure library (`merged_v3`, `figures_v3`) and the other two use v5 with its wider reranker pool, twin pull and window cap. The 0.936 file adds the six prompt flags from `--unit-line` to `--examples D2` to both the reader and the judge. The `--workers` flag only sets how many questions run in parallel.

Two limits are worth stating plainly. First, the reader and the judge are sampled from a hosted model, so a re-run reproduces the pipeline, not the bytes. Two identical Haiku passes differ on about 35 of 317 answers, and that is why the vote exists. The committed `raw.jsonl` of every pass and `judge.jsonl` of every judge run record what the models saw and what they said. Second, the two older files were made with earlier versions of the same scripts. The only difference in the prompts they built is one example in the rules, which read "53% -> 53" at the time and reads "47% -> 47" here, because 53 turned out to be a practice answer. The judge prompt is identical. The full development history, with every experiment and every intermediate run, is in a private repository (https://github.com/juliuslit/wattbot_2026), and I will open it to the organizers on request.

No submission was edited by hand. The reader never sees the practice answers except as the labelled examples in the 0.936 file.
