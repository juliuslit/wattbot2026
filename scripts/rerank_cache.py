"""Precompute reranked retrieval for every train and test question. Offline, no API.
For each question: fused ranking (dense + sparse + BM25, RRF) -> top CAND chunks rescored with
BAAI/bge-reranker-v2-m3 -> final order = RRF of (fused order, reranker order), which in the
evaluation kept every fused hit and added the reranker's. Appends one JSON line per question to
data/retrieval/rerank_fixed.jsonl: {id, fused: [...CAND ids], scores: [...], combined: [...]}.
Resumable: questions already in the file are skipped.
Usage: rerank_cache.py [CAND=100]
"""
import sys, json, pathlib, time
import pandas as pd, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from retrieve import Retriever
CAND = int(sys.argv[1]) if len(sys.argv) > 1 else 100
OUT = ROOT / "data/retrieval/rerank_fixed.jsonl"; OUT.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(l)["id"] for l in open(OUT)} if OUT.exists() else set()
R = Retriever("fixed")
Q = pd.concat([pd.read_csv(ROOT / "data/raw/train_QA.csv")[["id", "question"]], pd.read_csv(ROOT / "data/raw/test_Q.csv")[["id", "question"]]])
Q = Q[~Q.id.isin(done)]
print(f"{len(Q)} questions to rerank ({len(done)} already cached), {CAND} candidates each", flush=True)
from FlagEmbedding import FlagReranker
rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True, devices=["mps" if torch.backends.mps.is_available() else "cpu"])
def rrf(lists, k=60):
    sc = {}
    for lst in lists:
        for i, c in enumerate(lst): sc[c] = sc.get(c, 0) + 1 / (k + i + 1)
    return [c for c, _ in sorted(sc.items(), key=lambda x: -x[1])]
t0 = time.time()
with open(OUT, "a") as f:
    for n, q in enumerate(Q.itertuples(), 1):
        cand = R.ranked(q.id, q.question)[:CAND]
        scores = rr.compute_score([[q.question, R.by_id[c]["text"]] for c in cand], batch_size=32, max_length=512)
        rer = [c for _, c in sorted(zip(scores, cand), key=lambda x: -x[0])]
        f.write(json.dumps(dict(id=q.id, fused=cand, scores=[float(s) for s in scores], combined=rrf([cand, rer]))) + "\n"); f.flush()
        if n % 10 == 0: print(f"  {n}/{len(Q)}  {time.time()-t0:.0f}s", flush=True)
print(f"done in {time.time()-t0:.0f}s", flush=True)
