"""Reranker cache for the merged index, reusing the text scores already in rerank_fixed.jsonl.
For each question: merged first-stage top CAND; chunks without a cached score (all figure chunks, plus
any text chunk outside the fixed cache) are scored with the same bge reranker; combined = RRF(fused, by score).
Output data/retrieval/rerank_merged.jsonl in the rerank_fixed format. Resumable."""
import sys, json, pathlib, time
import pandas as pd, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from retrieve import Retriever, rrf
# Usage: rerank_merge.py [CAND=100] [STRATEGY=merged]   e.g. rerank_merge.py 100 merged_v2 -> data/retrieval/rerank_merged_v2.jsonl,
# reusing every text-chunk score already cached in rerank_fixed.jsonl and rerank_merged.jsonl (train, test and control questions).
CAND = int(sys.argv[1]) if len(sys.argv) > 1 else 100
STRATEGY = sys.argv[2] if len(sys.argv) > 2 else "merged"
OUT = ROOT / "data/retrieval" / f"rerank_{STRATEGY}.jsonl"
cache = {}
for name in ("rerank_fixed.jsonl", "rerank_merged.jsonl"):
    f = ROOT / "data/retrieval" / name
    if f.exists() and f != OUT:
        for l in open(f):
            r = json.loads(l); cache.setdefault(r["id"], {}).update({c: s for c, s in zip(r["fused"], r["scores"]) if c.rsplit("#", 1)[1].isdigit()})
PREV = sys.argv[3] if len(sys.argv) > 3 else ""   # e.g. merged_v2: reuse its scores for units whose id and text are unchanged
R = Retriever(STRATEGY)
if PREV:
    prev_text = {}
    for l in open(ROOT / "data/chunks" / f"{PREV}.jsonl"):
        c = json.loads(l); prev_text[c["chunk_id"]] = c["text"]
    same = {cid for cid, c in R.by_id.items() if prev_text.get(cid) == c["text"]}
    reused = 0
    for l in open(ROOT / "data/retrieval" / f"rerank_{PREV}.jsonl"):
        r = json.loads(l)
        for c, sc in zip(r["fused"], r["scores"]):
            if c in same: cache.setdefault(r["id"], {})[c] = sc; reused += 1
    print(f"reusing {reused} scores from {PREV} for {len(same)} unchanged units", flush=True)
done = {json.loads(l)["id"] for l in open(OUT)} if OUT.exists() else set()
Q = pd.concat([pd.read_csv(ROOT / "data/raw/train_QA.csv")[["id", "question"]], pd.read_csv(ROOT / "data/raw/test_Q.csv")[["id", "question"]],
               pd.read_csv(ROOT / "data/eval/devset/controls_QA.csv")[["id", "question"]]])
Q = Q[~Q.id.isin(done)]
print(f"{len(Q)} questions ({len(done)} cached), {CAND} candidates each", flush=True)
from FlagEmbedding import FlagReranker
rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True, devices=["mps" if torch.backends.mps.is_available() else "cpu"])
t0 = time.time(); new_pairs = 0
with open(OUT, "a") as f:
    for n, q in enumerate(Q.itertuples(), 1):
        cand = R.ranked(q.id, q.question)[:CAND]; have = cache.get(q.id, {})
        todo = [c for c in cand if c not in have]
        if todo:
            sc = rr.compute_score([[q.question, R.by_id[c]["text"]] for c in todo], batch_size=32, max_length=512)
            have = {**have, **{c: float(s) for c, s in zip(todo, [sc] if isinstance(sc, float) else sc)}}; new_pairs += len(todo)
        scores = [have[c] for c in cand]
        rer = [c for _, c in sorted(zip(scores, cand), key=lambda x: -x[0])]
        f.write(json.dumps(dict(id=q.id, fused=cand, scores=scores, combined=rrf([cand, rer]), n_fig=sum(1 for c in cand if not c.rsplit("#", 1)[1].isdigit()))) + "\n"); f.flush()
        if n % 20 == 0: print(f"  {n}/{len(Q)}  {time.time()-t0:.0f}s  new pairs so far {new_pairs}", flush=True)
print(f"done in {time.time()-t0:.0f}s, {new_pairs} new pairs scored", flush=True)
