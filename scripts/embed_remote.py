"""Embedding on a Kaggle GPU instead of the laptop (companion of kaggle_gpu/embed_gpu.py). Same outputs as embed_bge_m3.py.

  embed_remote.py pack  STRATEGY [STRATEGY ...]   -> data/index/remote/<bundle>/{STRATEGY.jsonl ..., dataset-metadata.json}
  embed_remote.py merge STRATEGY OUT_DIR          -> data/index/STRATEGY_dense.npy, _sparse.pkl, _ids.json (refuses to overwrite)

pack copies the chunk files (chunk_id + text only) into one bundle; merge converts the notebook's <STRATEGY>_dense.npy /
_sparse.json / _ids.json into the pickle layout retrieve.py reads, after checking the ids match data/chunks/STRATEGY.jsonl.
"""
import sys, json, pathlib, pickle, shutil
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; IDX = ROOT / "data/index"

def pack(strategies):
    out = IDX / "remote" / "-".join(strategies); out.mkdir(parents=True, exist_ok=True)
    for s in strategies:
        with open(out / f"{s}.jsonl", "w") as f:
            for l in open(ROOT / "data/chunks" / f"{s}.jsonl"):
                c = json.loads(l); f.write(json.dumps(dict(chunk_id=c["chunk_id"], text=c["text"])) + "\n")
    slug = "wattbot-embed-" + "-".join(s.replace("_", "-") for s in strategies)
    json.dump({"title": slug, "id": f"USERNAME/{slug}", "licenses": [{"name": "CC0-1.0"}]}, open(out / "dataset-metadata.json", "w"), indent=1)
    print(f"bundle -> {out} ({sum(f.stat().st_size for f in out.glob('*.jsonl')) / 1e6:.1f} MB)")

def merge(strategy, out_dir):
    out_dir = pathlib.Path(out_dir)
    if (IDX / f"{strategy}_dense.npy").exists(): sys.exit(f"{strategy} index exists; never overwritten")
    ids = json.load(open(out_dir / f"{strategy}_ids.json"))
    want = [json.loads(l)["chunk_id"] for l in open(ROOT / "data/chunks" / f"{strategy}.jsonl")]
    if ids != want: sys.exit(f"id mismatch: {len(ids)} embedded vs {len(want)} chunks")
    dense = np.load(out_dir / f"{strategy}_dense.npy"); sparse = json.load(open(out_dir / f"{strategy}_sparse.json"))
    assert dense.shape == (len(ids), 1024) and len(sparse) == len(ids)
    np.save(IDX / f"{strategy}_dense.npy", dense.astype(np.float32)); pickle.dump(sparse, open(IDX / f"{strategy}_sparse.pkl", "wb"))
    json.dump(ids, open(IDX / f"{strategy}_ids.json", "w"))
    print(f"{strategy}: {len(ids)} chunks -> data/index/{strategy}_*")

if __name__ == "__main__":
    if sys.argv[1] == "pack": pack(sys.argv[2:])
    elif sys.argv[1] == "merge": merge(sys.argv[2], sys.argv[3])
    else: sys.exit(__doc__)
