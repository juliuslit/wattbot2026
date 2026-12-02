"""One index where figure descriptions compete with text passages from the first stage.
Concatenates data/chunks/fixed.jsonl + figures.jsonl -> merged.jsonl and the two BGE-M3 indexes
(same model, so nothing is re-embedded) -> data/index/merged_*. Order: text chunks, then figures."""
import json, pickle, pathlib, sys, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; IDX = ROOT / "data/index"
# Usage: build_merged_index.py [OUT=merged] [STRATEGIES...=fixed figures]   e.g. build_merged_index.py merged_v5 fixed figures_v5
NAME = sys.argv[1] if len(sys.argv) > 1 else "merged"; PARTS = sys.argv[2:] or ["fixed", "figures"]
if (IDX / f"{NAME}_dense.npy").exists(): raise SystemExit(f"{NAME} index exists; never overwritten")
chunks, dense, sparse, ids = [], [], [], []
for s in PARTS:
    cs = [json.loads(l) for l in open(ROOT / "data/chunks" / f"{s}.jsonl")]
    sid = json.load(open(IDX / f"{s}_ids.json")); assert sid == [c["chunk_id"] for c in cs], f"{s}: index order != chunk order"
    chunks += cs; dense.append(np.load(IDX / f"{s}_dense.npy")); sparse += pickle.load(open(IDX / f"{s}_sparse.pkl", "rb")); ids += sid
assert len(set(ids)) == len(ids), "duplicate chunk ids"
with open(ROOT / "data/chunks" / f"{NAME}.jsonl", "w") as f:
    for c in chunks: f.write(json.dumps(c) + "\n")
np.save(IDX / f"{NAME}_dense.npy", np.concatenate(dense)); pickle.dump(sparse, open(IDX / f"{NAME}_sparse.pkl", "wb")); json.dump(ids, open(IDX / f"{NAME}_ids.json", "w"))
print(f"{NAME}: {len(chunks)} chunks ({len(dense[0])} text + {len(dense[1])} figure), dense {np.concatenate(dense).shape}")
