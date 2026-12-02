"""What the retry sends for each of its documents.
Before: the full text of each document, cut blind at 240,000 characters (iea2025 and amazon2023 lose 50 to 70%).
Now (generate.py --retry-sections CAP, CAP in tokens, 0 = old behaviour):
  * a document whose whole text fits the cap is still sent in full: sections can only lose passages that full text keeps;
  * a longer document is sent as the sections around its hits: each of its text chunks in the top POOL of the ranking,
    plus NEIGH chunks on either side, merged into runs and written in document order, until the cap is reached.
    Hits are taken in rank order, so the best-ranked passages always get their context first.
Chunks are the 400-token windows of data/chunks/<strategy>.jsonl (80-token overlap, so adjacent chunks repeat a little)."""
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT_DIR = ROOT / "data" / "text" / "pymupdf4llm"
POOL, NEIGH = 100, 2
CPT = 2.5   # characters per Claude token, measured with count_tokens on five retry prompts (2.3 to 2.7); the old full_doc used 4, which undercounts by about 1.65x

def head(doc_id, meta):
    m = meta.loc[doc_id] if doc_id in meta.index else None
    return f"[{doc_id}] {m['title']} ({m['year']})" if m is not None else f"[{doc_id}]"

def full_doc(doc_id, meta, cap_tokens=60000):
    """The pre-Step-1a behaviour, unchanged: whole text, cut at cap_tokens*4 characters."""
    txt = (TEXT_DIR / f"{doc_id}.txt").read_text(errors="ignore")
    if len(txt) > cap_tokens * 4: txt = txt[:cap_tokens * 4] + "\n[... document truncated ...]"
    return f"=== FULL DOCUMENT {head(doc_id, meta)}\n{txt}\n"

def doc_sections(doc_id, fused, by_id, meta, cap_tokens, neigh=NEIGH, lead_if_no_hits=False):
    """Text to send for doc_id. Returns (text, kind, n_tokens_estimate) with kind 'full' or 'sections'."""
    txt = (TEXT_DIR / f"{doc_id}.txt").read_text(errors="ignore")
    if len(txt) <= cap_tokens * CPT:
        return f"=== FULL DOCUMENT {head(doc_id, meta)}\n{txt}\n", "full", int(len(txt) / CPT)
    idx = sorted(int(c.rsplit("#", 1)[1]) for c in by_id if c.rsplit("#", 1)[0] == doc_id and c.rsplit("#", 1)[1].isdigit())
    n = max(idx) + 1 if idx else 0
    hits = [int(c.rsplit("#", 1)[1]) for c in fused[:POOL]
            if c.rsplit("#", 1)[0] == doc_id and c.rsplit("#", 1)[1].isdigit()]
    if not hits and lead_if_no_hits: hits = list(range(0, n, 2 * neigh + 1))   # a named paper with no hit in the pool: its opening chunks
    chosen, tok = set(), 0
    for h in hits:                                   # rank order: best hits get their context first
        win = [i for i in range(h - neigh, h + neigh + 1) if 0 <= i < n and i not in chosen and f"{doc_id}#{i}" in by_id]
        add = sum(len(by_id[f"{doc_id}#{i}"]["text"]) / CPT for i in win)
        if chosen and tok + add > cap_tokens: break
        chosen.update(win); tok += add
    runs, cur = [], []
    for i in sorted(chosen):
        if cur and i != cur[-1] + 1: runs.append(cur); cur = []
        cur.append(i)
    if cur: runs.append(cur)
    parts = []
    for r in runs:
        h0 = by_id[f"{doc_id}#{r[0]}"].get("heading") or ""
        parts.append((f"Section: {h0}\n" if h0 else "") + "\n".join(by_id[f"{doc_id}#{i}"]["text"] for i in r))
    body = "\n\n[...]\n\n".join(parts)
    tok = int(tok)
    return (f"=== DOCUMENT {head(doc_id, meta)} (sections around the retrieved passages; {len(chosen)} of {n} passages, [...] marks omitted text)\n{body}\n", "sections", tok)

NAMED_NEIGH = 6
def retry_payload(docs, fused, by_id, meta, total=120000, max_doc=48000, min_doc=8000, named=()):
    """Texts for the retry documents inside one token budget. Order: the top-ranked document, then the papers the
    model named (wider windows of +-NAMED_NEIGH chunks and opening chunks when nothing of theirs is in the
    pool), then the remaining ranked documents. Each document gets the largest allowance that still leaves min_doc
    for every document after it (never more than max_doc): full text if the whole document fits that allowance,
    else its sections. Returns a list of (text, kind, tokens) in the order the documents are sent."""
    named = [d for d in named if d in docs]
    order = docs[:1] + named + [d for d in docs[1:] if d not in named]
    out, left = [], total
    for i, d in enumerate(order):
        allow = max(min_doc, min(max_doc, left - min_doc * (len(order) - i - 1)))
        r = doc_sections(d, fused, by_id, meta, allow, *((NAMED_NEIGH, True) if d in named else (NEIGH, False))); out.append((d,) + r); left -= r[3 - 1]
    return out

import re
_NAMED = {}
def named_docs(explanation, doc_ids):
    """Document ids the model names in an explanation. A paper is named if its id appears as a word
    ("zschache2025") or its id's letter prefix is followed within 40 characters by its year ("Patterson et al. (2021)",
    "IEA 2025"). Ids that share prefix and year (luccioni2025a/b/c) all match. Order: first mention first."""
    key = tuple(doc_ids)
    if key not in _NAMED:
        pats = []
        for d in doc_ids:
            m = re.fullmatch(r"([a-z]+?)(\d{4})[a-z]*", d)
            pats.append((d, re.compile(rf"\b{re.escape(d)}\b|\b{re.escape(m.group(1))}\b.{{0,40}}?\b{m.group(2)}\b", re.I | re.S) if m else re.compile(rf"\b{re.escape(d)}\b", re.I)))
        _NAMED[key] = pats
    hits = [(mo.start(), d) for d, pat in _NAMED[key] for mo in [pat.search(explanation or "")] if mo]
    return [d for _, d in sorted(hits)]

if __name__ == "__main__":   # dry run: sizes of the old and new retry payloads, no API
    import sys, json, pandas as pd
    sys.path.insert(0, str(ROOT / "scripts")); from retrieve import Retriever
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 24000
    meta = pd.read_csv(ROOT / "data/raw/metadata.csv").set_index("id")
    qs = {}
    for f in ("data/raw/train_QA.csv", "data/eval/devset/controls_QA.csv"):
        for _, r in pd.read_csv(ROOT / f).iterrows(): qs[r["id"]] = r["question"]
    ids = sys.argv[2].split(",") if len(sys.argv) > 2 else [q for q in qs if q.startswith("c")]
    R = Retriever("merged", rerank=True)
    rows = []
    for q in ids:
        fused = R.ranked(q, qs[q]); docs = list(dict.fromkeys(c.rsplit("#", 1)[0] for c in fused))
        old = int(sum(len(full_doc(d, meta)) / CPT for d in docs[:3]))
        new = retry_payload(docs[:5], fused, R.by_id, meta)
        rows.append(dict(id=q, old3_tok=old, new5_tok=sum(t for _, _, _, t in new), sections=sum(k == "sections" for _, _, k, _ in new),
                         docs=" ".join(f"{d}:{k[0]}" for d, _, k, _ in new)))
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    print(f"\nmean tokens old(3 full) {df.old3_tok.mean():,.0f}  new(5, cap {cap}) {df.new5_tok.mean():,.0f}  max new {df.new5_tok.max():,}")
