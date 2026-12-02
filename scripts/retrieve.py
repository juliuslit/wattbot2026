"""Retriever: dense + BGE-M3 sparse + BM25, reciprocal rank fusion. Same logic as eval_retrieval.py.
Queries are looked up by question id from the precomputed query embeddings (all train+test ids)."""
import json, pathlib, pickle, re
from collections import defaultdict
import numpy as np
from rank_bm25 import BM25Okapi

ROOT = pathlib.Path(__file__).resolve().parents[1]
IDX = ROOT / "data" / "index"

def tok(s):
    s = s.lower().replace("‑", "-"); s = re.sub(r"(?<=\w)-(?=\w)", "", s)
    return re.findall(r"[a-z0-9][a-z0-9.,]*[a-z0-9]|[a-z0-9]", s)

def rrf(lists, c=60):
    sc = defaultdict(float)
    for ranks in lists:
        for r, cid in enumerate(ranks): sc[cid] += 1 / (c + r + 1)
    return [x for x, _ in sorted(sc.items(), key=lambda x: -x[1])]

class Retriever:
    def __init__(self, strategy="structure", methods=("dense", "sparse", "bm25"), topn=100, rerank=False, rerank_name=None):
        self.methods, self.topn = methods, topn
        # optional precomputed cross-encoder reranking (scripts/rerank_cache.py). For a cached
        # question, ranked() returns the RRF of (fused order, reranker order) over the candidate pool,
        # followed by the rest of the fused list. Uncached questions fall back to the fused order.
        self.rr = {}
        if rerank:
            path = ROOT / "data" / "retrieval" / f"rerank_{rerank_name or strategy}.jsonl"   # rerank_name: an alternative cache for the same index (pool size or pool cap variants)
            for l in open(path): r = json.loads(l); self.rr[r["id"]] = r["combined"]
        self.chunks = [json.loads(l) for l in open(ROOT / "data" / "chunks" / f"{strategy}.jsonl")]
        self.cids = [c["chunk_id"] for c in self.chunks]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.twins = defaultdict(list)   # v5 two-unit charts: twin id -> all units of that chart (description + values parts)
        for c in self.chunks:
            if c.get("twin"): self.twins[c["twin"]].append(c["chunk_id"])
        self.qpos = {q: i for i, q in enumerate(json.load(open(IDX / "queries_ids.json")))}
        self.QD = np.load(IDX / "queries_dense.npy")
        self.QS = pickle.load(open(IDX / "queries_sparse.pkl", "rb"))
        self.D = np.load(IDX / f"{strategy}_dense.npy")
        S = pickle.load(open(IDX / f"{strategy}_sparse.pkl", "rb"))
        self.inv = defaultdict(list)
        for i, d in enumerate(S):
            for t, w in d.items(): self.inv[t].append((i, float(w)))
        self.bm25 = BM25Okapi([tok(c["text"]) for c in self.chunks])

    def _rank(self, method, qid, qtext):
        n = self.topn
        if method == "bm25":
            return [self.cids[i] for i in np.argsort(-self.bm25.get_scores(tok(qtext)))[:n]]
        if method == "dense":
            return [self.cids[i] for i in np.argsort(-(self.D @ self.QD[self.qpos[qid]]))[:n]]
        sc = np.zeros(len(self.chunks))
        for t, w in self.QS[self.qpos[qid]].items():
            for i, cw in self.inv.get(t, ()): sc[i] += float(w) * cw
        return [self.cids[i] for i in np.argsort(-sc)[:n]]

    def ranked(self, qid, qtext):
        """Full fused ranking of chunk ids (reranked head first, if a reranking is cached for qid)."""
        fused = rrf([self._rank(m, qid, qtext) for m in self.methods])
        if qid in self.rr:
            head = self.rr[qid]; seen = set(head)
            return head + [c for c in fused if c not in seen]
        return fused

    def expand(self, fused, k=10, neighbours=0, docs=0, per_doc=0, max_figs=0, twins=False, max_per_doc=0):
        """Chunk ids to show the model, in order.
        k          : top-k fused chunks (the seed set)
        neighbours : also include +-n adjacent chunks (same document) of every seed chunk
        docs/per_doc: for the first `docs` distinct documents in the fused ranking, include that
                     document's first `per_doc` chunks from the fused ranking (beyond the seed set)
        max_figs   : figure cap (merged index): at most this many figure chunks among the k seeds, the rest
                     filled with the next text chunks in rank order (0 = no cap; the seed set is fused[:k])"""
        if max_figs or twins or max_per_doc:
            seed, nfig, sset, per = [], 0, set(), {}
            for c in fused:
                if len(seed) == k: break
                if c in sset: continue
                is_fig = not c.rsplit("#", 1)[1].isdigit()
                if is_fig and max_figs and nfig >= max_figs: continue
                if max_per_doc and per.get(c.rsplit("#", 1)[0], 0) >= max_per_doc: continue   # document diversity: at most this many chunks per paper
                group = [c]
                if twins and is_fig:   # twin pull: a chart's description and values units travel together, counted within k
                    tw = self.by_id[c].get("twin")
                    if tw: group += [x for x in self.twins[tw] if x != c and x not in sset]
                for x in group:
                    if len(seed) == k: break
                    seed.append(x); sset.add(x); nfig += is_fig; per[x.rsplit("#", 1)[0]] = per.get(x.rsplit("#", 1)[0], 0) + 1
        else: seed = fused[:k]
        out = list(seed); seen = set(seed)
        def add(c):
            if c in self.by_id and c not in seen: seen.add(c); out.append(c)
        if neighbours:
            for c in seed:
                d, i = c.rsplit("#", 1)
                for j in range(1, neighbours + 1):
                    add(f"{d}#{int(i)-j}"); add(f"{d}#{int(i)+j}")
        if docs and per_doc:
            top_docs = list(dict.fromkeys(c.rsplit("#", 1)[0] for c in fused))[:docs]
            for d in top_docs:
                for c in [c for c in fused if c.rsplit("#", 1)[0] == d][:per_doc]: add(c)
        return out

    def top(self, qid, qtext, k=10, **kw):
        ids = self.expand(self.ranked(qid, qtext), k, **kw)
        # present in document order so neighbouring chunks read as continuous text
        def pos(c):   # text chunks are doc#<int>; figure chunks are doc#<label>-p<page>, kept in rank order
            d, i = c.rsplit("#", 1); return (d, int(i)) if i.isdigit() else (d, 10**6 + ids.index(c))
        return [self.by_id[c] for c in sorted(ids, key=pos)]
