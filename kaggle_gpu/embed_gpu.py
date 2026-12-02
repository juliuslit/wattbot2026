"""Kaggle GPU notebook: embed chunks with BGE-M3 exactly as scripts/embed_bge_m3.py does on the laptop (dense 1024-d + sparse
lexical weights, fp16, max_length 512; queries 256). Input: a dataset holding chunks.jsonl (one {"chunk_id","text"} per line) and
optionally queries.jsonl ({"id","question"}). Output in /kaggle/working: <name>_dense.npy, <name>_sparse.json (list of {token: weight}),
<name>_ids.json for every input file (name = the file's stem). scripts/embed_remote.py merge turns them into data/index files.
Local check:  CHUNKS=path/chunks.jsonl OUT=dir DEVICE=cpu FP16=0 python kaggle_gpu/embed_gpu.py
"""
import glob, json, os, subprocess, sys, time
try:
    from FlagEmbedding import BGEM3FlagModel
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "FlagEmbedding"]); from FlagEmbedding import BGEM3FlagModel
import numpy as np, torch
OUT = os.environ.get("OUT", "/kaggle/working"); os.makedirs(OUT, exist_ok=True)
dev = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
fp16 = os.environ.get("FP16", "1") == "1"
files = [os.environ["CHUNKS"]] if os.environ.get("CHUNKS") else sorted(glob.glob("/kaggle/input/**/*.jsonl", recursive=True))
if not files: print("no .jsonl under /kaggle/input"); sys.exit(1)
model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=fp16, devices=[dev])

def encode(texts, bs=32, max_len=512, slice_=256):
    dense, sparse = [], []; t0 = time.time()
    for s in range(0, len(texts), slice_):
        out = model.encode(texts[s:s + slice_], batch_size=bs, max_length=max_len, return_dense=True, return_sparse=True, return_colbert_vecs=False)
        dense.append(np.asarray(out["dense_vecs"], dtype=np.float32)); sparse.extend(out["lexical_weights"])
        if (s // slice_) % 4 == 0: print(f"  {min(s + slice_, len(texts))}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(dense), sparse

for f in files:
    name = os.path.splitext(os.path.basename(f))[0]
    rows = [json.loads(l) for l in open(f)]
    is_q = "question" in rows[0]
    texts = [r["question"] if is_q else r["text"] for r in rows]; ids = [r["id"] if is_q else r["chunk_id"] for r in rows]
    print(f"{name}: {len(rows)} {'queries' if is_q else 'chunks'} on {dev} fp16={fp16}", flush=True)
    t0 = time.time(); dense, sparse = encode(texts, max_len=256 if is_q else 512)
    np.save(f"{OUT}/{name}_dense.npy", dense)
    json.dump([{k: float(v) for k, v in d.items()} for d in sparse], open(f"{OUT}/{name}_sparse.json", "w"))
    json.dump(ids, open(f"{OUT}/{name}_ids.json", "w"))
    print(f"{name}: done in {time.time() - t0:.0f}s -> {OUT}/{name}_*", flush=True)
