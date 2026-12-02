"""Kaggle GPU notebook: score (question, chunk) pairs with bge-reranker-v2-m3, exactly as scripts/rerank_merge.py does on the laptop
(use_fp16, max_length 512). Input: the private dataset made by scripts/rerank_remote.py pack (pairs.jsonl). Output: /kaggle/working/scores.jsonl.
Run locally for a check:  PAIRS=path/to/pairs.jsonl OUT=scores.jsonl python kaggle_gpu/rerank_gpu.py
"""
import glob, json, os, subprocess, sys, time
try:
    from FlagEmbedding import FlagReranker
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "FlagEmbedding"]); from FlagEmbedding import FlagReranker
import torch
PAIRS = os.environ.get("PAIRS") or (glob.glob("/kaggle/input/**/pairs.jsonl", recursive=True) + [None])[0]
if PAIRS is None:
    print("pairs.jsonl not found under /kaggle/input; tree:", [str(x) for x in glob.glob("/kaggle/input/**", recursive=True)][:50]); sys.exit(1)
OUT = os.environ.get("OUT", "/kaggle/working/scores.jsonl")
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
rows = [json.loads(l) for l in open(PAIRS)]
print(f"{len(rows)} pairs from {PAIRS}; device {dev}", flush=True)
rr = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=True, devices=[dev])
t0 = time.time(); B = 256
with open(OUT, "w") as f:
    for i in range(0, len(rows), B):
        chunk = rows[i:i + B]
        sc = rr.compute_score([[r["question"], r["text"]] for r in chunk], batch_size=64, max_length=512)
        sc = [sc] if isinstance(sc, float) else sc
        for r, s in zip(chunk, sc): f.write(json.dumps(dict(qid=r["qid"], cid=r["cid"], score=float(s))) + "\n")
        if (i // B) % 10 == 0: print(f"  {i + len(chunk)}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
print(f"done: {len(rows)} pairs in {time.time() - t0:.0f}s -> {OUT}", flush=True)
