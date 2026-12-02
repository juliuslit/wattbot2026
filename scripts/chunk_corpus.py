"""Split extracted markdown into retrieval chunks.

Strategies:
  structure : cut at headings/paragraphs, pack to MAX_TOK, keep tables whole (split by rows
              with header repeated only if a table alone exceeds MAX_TOK), carry OVERLAP
              tokens from the previous chunk, prefix each chunk with its heading path.
  fixed     : sliding window of MAX_TOK tokens with OVERLAP, ignoring structure. Baseline.
Output: data/chunks/<strategy>.jsonl  one chunk per line.
"""
import json, pathlib, re, sys
import tiktoken

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "text" / "pymupdf4llm"
OUT = ROOT / "data" / "chunks"; OUT.mkdir(exist_ok=True)
MAX_TOK, OVERLAP = 400, 80
enc = tiktoken.get_encoding("cl100k_base")
ntok = lambda s: len(enc.encode(s))

def clean(s):
    s = s.replace("<br>", " ").replace("**", "")
    return re.sub(r"[ \t]{2,}", " ", s).strip()

def blocks(text):
    """Yield (kind, text) blocks: heading / table / para."""
    lines = text.split("\n"); i = 0; para = []
    def flush():
        nonlocal para
        if para: yield_list.append(("para", clean(" ".join(para)))); para = []
    yield_list = []
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            flush(); yield_list.append(("heading", clean(ln.lstrip("#")))); i += 1
        elif ln.startswith("|"):
            flush(); rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(clean(lines[i])); i += 1
            rows = [r for r in rows if not re.fullmatch(r"\|[-:| ]+\|", r)]  # drop |---|---|
            yield_list.append(("table", "\n".join(rows)))
        elif not ln.strip():
            flush(); i += 1
        else:
            para.append(ln.strip()); i += 1
    flush()
    return yield_list

def split_table(tbl):
    rows = tbl.split("\n"); head = rows[0]; body = rows[1:]; out = []; cur = [head]
    for r in body:
        if ntok("\n".join(cur + [r])) > MAX_TOK and len(cur) > 1:
            out.append("\n".join(cur)); cur = [head]
        cur.append(r)
    out.append("\n".join(cur)); return out

def tail(s, n):
    ids = enc.encode(s); return enc.decode(ids[-n:]) if len(ids) > n else s

def structure(doc_id, text):
    chunks, heading, cur, prev_tail = [], "", [], ""
    def emit():
        nonlocal cur, prev_tail
        if not cur: return
        body = "\n\n".join(cur)
        txt = (heading + "\n\n" if heading else "") + (prev_tail + "\n\n" if prev_tail else "") + body
        chunks.append(dict(doc_id=doc_id, chunk_id=f"{doc_id}#{len(chunks)}", heading=heading, text=txt, n_tok=ntok(txt)))
        prev_tail = tail(body, OVERLAP); cur = []
    for kind, b in blocks(text):
        if kind == "heading":
            emit(); heading = b; prev_tail = ""; continue
        if kind == "table":
            # attach a preceding caption-like paragraph to the table
            cap = cur.pop() if cur and re.match(r"(?i)^(table|tab\.)\s*\w+", cur[-1]) and ntok(cur[-1]) < 120 else None
            emit(); prev_tail = ""                   # no prose overlap bleeding into a table chunk
            for part in ([b] if ntok(b) <= MAX_TOK else split_table(b)):
                cur = [cap + "\n" + part if cap else part]; emit()
            prev_tail = ""                           # and none bleeding out of it
            continue
        if cur and ntok("\n\n".join(cur + [b])) > MAX_TOK:
            emit()
        if ntok(b) > MAX_TOK:                        # a single oversize paragraph: window it
            ids = enc.encode(b); step = MAX_TOK - OVERLAP
            for s in range(0, len(ids), step):
                cur = [enc.decode(ids[s:s+MAX_TOK])]; emit()
                if s + MAX_TOK >= len(ids): break
            continue
        cur.append(b)
    emit()
    return chunks

def fixed(doc_id, text):
    ids = enc.encode(clean(re.sub(r"\n+", " ", text))); step = MAX_TOK - OVERLAP; out = []
    for s in range(0, len(ids), step):
        t = enc.decode(ids[s:s+MAX_TOK])
        out.append(dict(doc_id=doc_id, chunk_id=f"{doc_id}#{len(out)}", heading="", text=t, n_tok=ntok(t)))
        if s + MAX_TOK >= len(ids): break
    return out

STRATS = {"structure": structure, "fixed": fixed}
for name in (sys.argv[1:] or STRATS):
    fn = STRATS[name]; n = 0; toks = []
    with open(OUT / f"{name}.jsonl", "w") as f:
        for p in sorted(SRC.glob("*.txt")):
            for c in fn(p.stem, p.read_text()):
                f.write(json.dumps(c) + "\n"); n += 1; toks.append(c["n_tok"])
    toks.sort()
    print(f"{name}: {n} chunks, tokens median {toks[len(toks)//2]}, p90 {toks[int(len(toks)*.9)]}, max {toks[-1]}")
