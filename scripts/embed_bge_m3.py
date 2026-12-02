"""Embed every chunk with BGE-M3: dense (1024-d) and sparse (token->weight) in one pass.
Output: data/index/<strategy>_dense.npy, data/index/<strategy>_sparse.pkl, data/index/<strategy>_ids.json
Also embeds all train+test questions once: data/index/queries_dense.npy / queries_sparse.pkl / queries_ids.json"""
import json, pathlib, pickle, sys, time
import numpy as np, pandas as pd
from FlagEmbedding import BGEM3FlagModel

ROOT = pathlib.Path(__file__).resolve().parents[1]
IDX = ROOT / "data" / "index"; IDX.mkdir(exist_ok=True)
model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, devices=["mps"])

def encode(texts, bs=32, max_len=512, slice_=256):
    dense, sparse = [], []; t0 = time.time()
    for s in range(0, len(texts), slice_):
        out = model.encode(texts[s:s+slice_], batch_size=bs, max_length=max_len, return_dense=True, return_sparse=True, return_colbert_vecs=False)
        dense.append(np.asarray(out["dense_vecs"], dtype=np.float32)); sparse.extend(out["lexical_weights"])
        print(f"  {min(s+slice_, len(texts))}/{len(texts)}  {time.time()-t0:.0f}s", flush=True)
    return np.concatenate(dense), sparse

for strat in sys.argv[1:] or ["structure", "fixed"]:
    if (IDX / f"{strat}_dense.npy").exists(): print(strat, "cached"); continue
    chunks = [json.loads(l) for l in open(ROOT / "data" / "chunks" / f"{strat}.jsonl")]
    t0 = time.time()
    dense, sparse = encode([c["text"] for c in chunks])
    np.save(IDX / f"{strat}_dense.npy", dense)
    pickle.dump(sparse, open(IDX / f"{strat}_sparse.pkl", "wb"))
    json.dump([c["chunk_id"] for c in chunks], open(IDX / f"{strat}_ids.json", "w"))
    print(f"{strat}: {len(chunks)} chunks embedded in {time.time()-t0:.0f}s", flush=True)

if not (IDX / "queries_dense.npy").exists():
    q = pd.concat([pd.read_csv(ROOT/"data"/"raw"/"train_QA.csv")[["id","question"]], pd.read_csv(ROOT/"data"/"raw"/"test_Q.csv")[["id","question"]]])
    dense, sparse = encode(q["question"].tolist(), bs=32, max_len=256)
    np.save(IDX / "queries_dense.npy", dense); pickle.dump(sparse, open(IDX / "queries_sparse.pkl", "wb"))
    json.dump(q["id"].tolist(), open(IDX / "queries_ids.json", "w"))
    print(f"{len(q)} queries embedded")
