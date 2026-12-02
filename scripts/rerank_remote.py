"""Reranker cache built on a rented or free GPU (Kaggle notebook) instead of the laptop. Same output as rerank_merge.py.

  rerank_remote.py pack  STRATEGY [PREV] [CAND=100] [NAME=STRATEGY]  -> data/retrieval/remote/NAME/{pairs.jsonl, cand.jsonl, dataset-metadata.json, strategy.txt}
  rerank_remote.py merge NAME SCORES.jsonl                            -> data/retrieval/rerank_NAME.jsonl (refuses to overwrite)
NAME lets one index carry several reranker caches (e.g. merged_v5_c200 = the merged_v5 index with a 200-candidate pool);
retrieve.Retriever(strategy, rerank=True, rerank_name=NAME) reads it.

pack: for every train, test and control question, the first-stage top CAND of the index STRATEGY; scores already cached
(rerank_fixed.jsonl, rerank_merged.jsonl, and PREV for units whose text is unchanged) are kept in cand.jsonl; the pairs
still to score go to pairs.jsonl (question text + chunk text, one line per pair). The GPU side is kaggle_gpu/rerank_gpu.py,
which reads pairs.jsonl and writes scores.jsonl ({"qid","cid","score"}). merge joins the two into the usual cache format:
id, fused (the candidates), scores, combined = RRF(fused order, score order), n_fig.
"""
import sys, json, pathlib
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from retrieve import Retriever, rrf

def questions():
    return pd.concat([pd.read_csv(ROOT / "data/raw/train_QA.csv")[["id", "question"]], pd.read_csv(ROOT / "data/raw/test_Q.csv")[["id", "question"]],
                      pd.read_csv(ROOT / "data/eval/devset/controls_QA.csv")[["id", "question"]]])

def pack(strategy, prev="", cand_n=100, name=None):
    name = name or strategy; out = ROOT / "data/retrieval/remote" / name; out.mkdir(parents=True, exist_ok=True); (out / "strategy.txt").write_text(strategy)
    cache = {}
    for fn in ("rerank_fixed.jsonl", "rerank_merged.jsonl"):
        f = ROOT / "data/retrieval" / fn
        if f.exists():
            for l in open(f):
                r = json.loads(l); cache.setdefault(r["id"], {}).update({c: s for c, s in zip(r["fused"], r["scores"]) if c.rsplit("#", 1)[1].isdigit()})
    R = Retriever(strategy)
    if prev:
        prev_text = {json.loads(l)["chunk_id"]: json.loads(l)["text"] for l in open(ROOT / "data/chunks" / f"{prev}.jsonl")}
        same = {cid for cid, c in R.by_id.items() if prev_text.get(cid) == c["text"]}; reused = 0
        for l in open(ROOT / "data/retrieval" / f"rerank_{prev}.jsonl"):
            r = json.loads(l)
            for c, sc in zip(r["fused"], r["scores"]):
                if c in same: cache.setdefault(r["id"], {})[c] = sc; reused += 1
        print(f"reusing {reused} scores from {prev} for {len(same)} unchanged units")
    n_pairs = 0
    with open(out / "cand.jsonl", "w") as fc, open(out / "pairs.jsonl", "w") as fp:
        for q in questions().itertuples():
            cand = R.ranked(q.id, q.question)[:cand_n]; have = cache.get(q.id, {})
            fc.write(json.dumps(dict(id=q.id, cand=cand, have={c: have[c] for c in cand if c in have})) + "\n")
            for c in cand:
                if c not in have: fp.write(json.dumps(dict(qid=q.id, question=q.question, cid=c, text=R.by_id[c]["text"])) + "\n"); n_pairs += 1
    (out / "prev.txt").write_text(prev)
    slug = f"wattbot-rerank-{name.replace('_', '-')}"
    json.dump({"title": slug, "id": f"USERNAME/{slug}", "licenses": [{"name": "CC0-1.0"}]}, open(out / "dataset-metadata.json", "w"), indent=1)
    print(f"{n_pairs} pairs to score -> {out}/pairs.jsonl ({(out / 'pairs.jsonl').stat().st_size / 1e6:.1f} MB); candidates -> cand.jsonl; dataset-metadata.json (fill USERNAME)")

def merge(strategy, scores_file):
    OUT = ROOT / "data/retrieval" / f"rerank_{strategy}.jsonl"
    if OUT.exists(): sys.exit(f"{OUT} exists; never overwritten")
    sc = {}
    for l in open(scores_file):
        r = json.loads(l); sc[(r["qid"], r["cid"])] = float(r["score"])
    n = 0; missing = 0
    with open(OUT, "w") as f:
        for l in open(ROOT / "data/retrieval/remote" / strategy / "cand.jsonl"):
            r = json.loads(l); cand = r["cand"]; have = r["have"]
            scores = []
            for c in cand:
                if c in have: scores.append(have[c])
                elif (r["id"], c) in sc: scores.append(sc[(r["id"], c)])
                else: missing += 1; scores.append(-1e9)
            rer = [c for _, c in sorted(zip(scores, cand), key=lambda x: -x[0])]
            f.write(json.dumps(dict(id=r["id"], fused=cand, scores=scores, combined=rrf([cand, rer]), n_fig=sum(1 for c in cand if not c.rsplit("#", 1)[1].isdigit()))) + "\n"); n += 1
    print(f"{n} questions -> {OUT}; pairs without a score: {missing}" + (" (ABORT: do not use this cache)" if missing else ""))
    if missing: OUT.unlink()

if __name__ == "__main__":
    if sys.argv[1] == "pack": pack(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "", int(sys.argv[4]) if len(sys.argv) > 4 else 100, sys.argv[5] if len(sys.argv) > 5 else None)
    elif sys.argv[1] == "merge": merge(sys.argv[2], sys.argv[3])
    else: sys.exit(__doc__)
