"""Make the control questions (data/eval/devset/controls_QA.csv) runnable by generate.py --split controls.
generate.py looks questions up by id in three precomputed places, which hold only train and test ids:
  1. data/index/queries_dense.npy, queries_sparse.pkl, queries_ids.json   (BGE-M3 query embeddings)
  2. data/retrieval/rerank_fixed.jsonl                                    (reranker cache, text index)
  3. data/retrieval/rerank_merged.jsonl                                   (reranker cache, merged index)
This script appends the control questions to all three, with the same models and settings as
embed_bge_m3.py, rerank_cache.py and rerank_merge.py. Existing rows are never changed. It is resumable:
ids already present are skipped. The three query-embedding files are copied to *.before_controls once.
Run on the Mac:  .venv/bin/python scripts/prepare_controls.py        (about 30 to 40 minutes, no API)
"""
import json, pathlib, pickle, shutil, sys, time
import numpy as np, pandas as pd, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
IDX = ROOT / "data" / "index"; RET = ROOT / "data" / "retrieval"
CAND = 100
Q = pd.read_csv(ROOT / "data/eval/devset/controls_QA.csv")[["id", "question"]]
dev = "mps" if torch.backends.mps.is_available() else "cpu"

# 1. query embeddings -------------------------------------------------------------------------
ids = json.load(open(IDX / "queries_ids.json"))
todo = Q[~Q.id.isin(ids)]
print(f"query embeddings: {len(todo)} control questions to add ({len(Q) - len(todo)} already there)", flush=True)
if len(todo):
    from FlagEmbedding import BGEM3FlagModel
    for f in ("queries_dense.npy", "queries_sparse.pkl", "queries_ids.json"):
        if not (IDX / (f + ".before_controls")).exists(): shutil.copy2(IDX / f, IDX / (f + ".before_controls"))
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, devices=[dev])
    out = model.encode(todo.question.tolist(), batch_size=32, max_length=256, return_dense=True, return_sparse=True, return_colbert_vecs=False)
    dense = np.load(IDX / "queries_dense.npy"); sparse = pickle.load(open(IDX / "queries_sparse.pkl", "rb"))
    new_dense = np.asarray(out["dense_vecs"], dtype=np.float32)
    assert new_dense.shape[1] == dense.shape[1] and len(dense) == len(sparse) == len(ids), "index files out of step; nothing written"
    dense2 = np.concatenate([dense, new_dense]); sparse2 = list(sparse) + list(out["lexical_weights"]); ids2 = ids + todo.id.tolist()
    assert len(dense2) == len(sparse2) == len(ids2)
    np.save(IDX / "queries_dense.npy", dense2); pickle.dump(sparse2, open(IDX / "queries_sparse.pkl", "wb")); json.dump(ids2, open(IDX / "queries_ids.json", "w"))
    print(f"  queries now {len(ids2)} (was {len(ids)})", flush=True)
    del model

# 2 and 3. reranker caches --------------------------------------------------------------------
from retrieve import Retriever, rrf
from FlagEmbedding import FlagReranker
rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True, devices=[dev])

def done(path): return {json.loads(l)["id"] for l in open(path)} if path.exists() else set()

path = RET / "rerank_fixed.jsonl"; todo = Q[~Q.id.isin(done(path))]
print(f"rerank_fixed: {len(todo)} to add", flush=True)
if len(todo):
    R = Retriever("fixed"); t0 = time.time()
    with open(path, "a") as f:
        for n, q in enumerate(todo.itertuples(), 1):
            cand = R.ranked(q.id, q.question)[:CAND]
            scores = rr.compute_score([[q.question, R.by_id[c]["text"]] for c in cand], batch_size=32, max_length=512)
            rer = [c for _, c in sorted(zip(scores, cand), key=lambda x: -x[0])]
            f.write(json.dumps(dict(id=q.id, fused=cand, scores=[float(s) for s in scores], combined=rrf([cand, rer]))) + "\n"); f.flush()
            if n % 5 == 0: print(f"  {n}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    del R

path = RET / "rerank_merged.jsonl"; todo = Q[~Q.id.isin(done(path))]
print(f"rerank_merged: {len(todo)} to add", flush=True)
if len(todo):
    cache = {}
    for l in open(RET / "rerank_fixed.jsonl"):
        r = json.loads(l)
        if r["id"] in set(todo.id): cache[r["id"]] = dict(zip(r["fused"], r["scores"]))
    R = Retriever("merged"); t0 = time.time()
    with open(path, "a") as f:
        for n, q in enumerate(todo.itertuples(), 1):
            cand = R.ranked(q.id, q.question)[:CAND]; have = cache.get(q.id, {})
            new = [c for c in cand if c not in have]
            if new:
                sc = rr.compute_score([[q.question, R.by_id[c]["text"]] for c in new], batch_size=32, max_length=512)
                have = {**have, **{c: float(s) for c, s in zip(new, [sc] if isinstance(sc, float) else sc)}}
            scores = [have[c] for c in cand]
            rer = [c for _, c in sorted(zip(scores, cand), key=lambda x: -x[0])]
            f.write(json.dumps(dict(id=q.id, fused=cand, scores=scores, combined=rrf([cand, rer]), n_fig=sum(1 for c in cand if not c.rsplit("#", 1)[1].isdigit()))) + "\n"); f.flush()
            if n % 5 == 0: print(f"  {n}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
print("done. Next: generate.py --split controls ... (see data/eval/devset/README.md)")
