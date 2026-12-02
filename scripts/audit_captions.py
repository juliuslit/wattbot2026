"""Caption audit: every "Figure N" / "Table N" caption in the extracted text should have
a vision unit (a figure or table description chunk). Offline, no API.

A caption is a line of data/text/pymupdf4llm/<doc>.txt that starts (after markdown such as **, |, ####) with
Figure / Fig. / Table / Tab. and an identifier (1, 1.1, 2a, S1, A.1, IV), followed by a delimiter (. : | > ** or the
end of the line), not by prose: "Figure 6 shows ..." is a cross-reference, not a caption, and is not counted.
Vision units are read from a chunk file (default data/chunks/figures.jsonl); the label is parsed from the heading
field ("Fig. 7 (page 12)", "TABLE IV (page 8)"). Identifiers are compared after normalising: upper case, roman
numerals to arabic, trailing punctuation dropped; a caption "2a" also accepts a unit labelled "2".
The page of each caption is found by searching the PDF's pages (PyMuPDF) for the label and the caption's first
words, so the vision pass can re-send exactly those pages; blank when the search finds nothing.

Output: data/eval/figures/caption_audit<_tag>.csv with one row per caption
        (doc, kind, ident, page, caption, has_unit, unit_id) and a summary on stdout.
Usage: audit_captions.py [--units data/chunks/figures.jsonl] [--tag name] [--missing]
       --missing lists the captions without a unit, paper by paper.
"""
import argparse, json, pathlib, re, sys
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = ROOT / "data" / "text" / "pymupdf4llm"
OUT = ROOT / "data" / "eval" / "figures"

CAP = re.compile(r"^[\s*|#_>]{0,8}(Figure|Fig\.|FIGURE|Fig|Table|TABLE|Tab\.)\s*"
                 r"([A-Z]?\d+(?:\.\d+)?[a-z]?|[IVXLC]+)\b[*_]{0,2}\s*(?:[.:|>⊳\-–—]|$|\s{2,})(.*)$")
LABEL = re.compile(r"(?i)^\s*(fig(?:ure)?|table|tab)\.?\s*([A-Z]?\d+(?:\.\d+)?[a-z]?|[IVXLC]+)\b")
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}

def roman_to_int(s):
    total = 0
    for i, ch in enumerate(s):
        v = ROMAN[ch]
        total += -v if i + 1 < len(s) and ROMAN[s[i + 1]] > v else v
    return total

def norm_ident(s):
    s = s.strip().rstrip(".:").upper()
    return str(roman_to_int(s)) if s and all(ch in ROMAN for ch in s) else s

def kind_of(word):
    return "fig" if word.lower().startswith("fig") else "tab"

def parse_label(label):
    """'Fig. 7 (page 12)' -> ('fig', '7'); None when the heading is not a Figure/Table label."""
    m = LABEL.match(label or "")
    return (kind_of(m.group(1)), norm_ident(m.group(2))) if m else None

def captions(doc):
    """(kind, ident, caption text) for every caption in the extracted text of doc, first occurrence per label."""
    seen, out = set(), []
    for line in (TEXT / f"{doc}.txt").read_text().split("\n"):
        m = CAP.match(line)
        if not m: continue
        key = (kind_of(m.group(1)), norm_ident(m.group(2)))
        if key in seen: continue
        seen.add(key)
        body = re.sub(r"[*_|#>⊳]+", " ", m.group(3)); body = re.sub(r"\s+", " ", body).strip()
        out.append((key[0], key[1], f"{m.group(1)} {m.group(2)} {body}"[:160]))
    return out

def units(path):
    """{(doc, kind, ident): chunk_id} for every vision unit whose heading is a Figure/Table label."""
    out = {}
    for line in open(path):
        c = json.loads(line); p = parse_label(c.get("heading", ""))
        if p: out.setdefault((c["doc_id"], p[0], p[1]), c["chunk_id"])
    return out

def page_texts(doc):
    try:
        import fitz
        with fitz.open(ROOT / "data" / "corpus" / f"{doc}.pdf") as d:
            return [re.sub(r"\s+", " ", pg.get_text()).lower() for pg in d]
    except Exception:
        return []

def find_page(pages, caption):
    """1-based page whose text contains the caption's label and first words; '' if none."""
    clean = lambda s: " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())
    words = clean(caption).split(); pages = [clean(t) for t in pages]
    for n in (8, 5, 3):
        probe = " ".join(words[:n])
        hits = [i + 1 for i, t in enumerate(pages) if probe in t]
        if len(hits) == 1: return hits[0]
        if hits and n == 3: return hits[0]
    return ""

def audit(units_path=ROOT / "data" / "chunks" / "figures.jsonl", tag="", pages=True, quiet=False):
    U = units(units_path); rows = []
    for f in sorted(TEXT.glob("*.txt")):
        doc = f.stem; pt = page_texts(doc) if pages else []
        for kind, ident, cap in captions(doc):
            uid = U.get((doc, kind, ident)) or (U.get((doc, kind, ident[:-1])) if ident[-1:].isalpha() and len(ident) > 1 else None)
            rows.append(dict(doc=doc, kind=kind, ident=ident, page=find_page(pt, cap) if pt else "", caption=cap,
                             has_unit=uid is not None, unit_id=uid or ""))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"caption_audit{('_' + tag) if tag else ''}.csv"; df.to_csv(out, index=False)
    if not quiet:
        print(f"Caption audit of {units_path.relative_to(ROOT) if str(units_path).startswith(str(ROOT)) else units_path} "
              f"against the captions in data/text/pymupdf4llm ({df.doc.nunique()} papers with captions):")
        for kind, name in (("fig", "figures"), ("tab", "tables")):
            s = df[df.kind == kind]
            print(f"  {name:8s} {int(s.has_unit.sum()):4d} of {len(s):4d} captions have a vision unit ({s.has_unit.mean():.1%}); "
                  f"{s[~s.has_unit].doc.nunique()} papers with gaps")
        print(f"  wrote {out.relative_to(ROOT)}")
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=str(ROOT / "data" / "chunks" / "figures.jsonl"))
    ap.add_argument("--tag", default=""); ap.add_argument("--missing", action="store_true")
    ap.add_argument("--no-pages", action="store_true", help="skip the PDF page lookup (faster)")
    a = ap.parse_args()
    df = audit(pathlib.Path(a.units), a.tag, pages=not a.no_pages)
    if a.missing:
        miss = df[~df.has_unit]
        print(f"\nCaptions without a vision unit ({len(miss)}):")
        for doc, g in miss.groupby("doc"):
            print(f"  {doc}: " + "; ".join(f"{k} {i}" + (f" (p{p})" if p != "" else "") for k, i, p in zip(g.kind, g.ident, g.page)))
