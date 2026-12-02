"""Build retrievable units from the Haiku vision pass (scripts/vision_pass.py).

One unit per chart panel, one per table (long tables: header + row groups), one per map or diagram, one per captioned
image. Sources, in order: paper title and year (data/raw/metadata.csv); section (last markdown heading before the caption
in data/text/pymupdf4llm/<doc>.txt, else the vision section_heading, carried forward across pages); caption (text layer,
else the vision caption); figure summary, description, axes, legend, notes (page read); values (crop read of record per
data/figures/checks_haiku_v2_items.csv, else the page read), marked e = estimated; sentences in the paper citing the item.
Under 512 cl100k tokens (values lists are cut with a note when needed). Ids keep the doc#<label>-p<N> form, with a panel
slug for multi-panel figures; headings "Fig. 5 Mamba (page 5)" parse with audit_captions.parse_label.
Output: data/chunks/figures_v2.jsonl (never overwrites an existing file unless --force). Offline.
Usage: build_vision_units.py [--out data/chunks/figures_v2.jsonl] [--force]
"""
import argparse, json, pathlib, re, sys
import pandas as pd, tiktoken
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import audit_captions as ac

ROOT = pathlib.Path(__file__).resolve().parents[1]; FIG = ROOT / "data/figures"; TEXT = ROOT / "data/text/pymupdf4llm"
PAGES_DIR = FIG / "pages_haiku_v2"; ITEMS_DIR = FIG / "items_haiku_v2"
MAX_TOK = 500; enc = tiktoken.get_encoding("cl100k_base"); ntok = lambda s: len(enc.encode(s))
TWO_UNITS = False   # --two-units (v5): every chart panel becomes a description unit plus one or more values units (parts of <= MAX_TOK), nothing cut; field twin = shared id
DESC_FIRST = False   # --desc-first (v4): the full description (or figure summary) goes before the values and is never cut; values fill the rest
meta = pd.read_csv(ROOT / "data/raw/metadata.csv", encoding="utf-8-sig").set_index("id")

def label_regex(label):
    """Regex matching references to this label in prose: 'Fig. 5', 'Figure 5', 'Fig 5', 'Table IV', 'Table B1', 'Fig 3.1'."""
    p = ac.parse_label(label)
    if not p: return None
    kind, ident = p
    raw = re.match(r"(?i)^\s*(?:fig(?:ure)?|table|tab)\.?\s*([A-Za-z]?\d+(?:\.\d+)?[a-z]?|[IVXLC]+)", label).group(1)
    word = r"(?:Fig\.?|Figure|FIGURE)" if kind == "fig" else r"(?:Table|TABLE|Tab\.)"
    return re.compile(rf"\b{word}\s*{re.escape(raw)}(?!\d|\.\d|[a-z])")

def doc_text(doc, _cache={}):
    if doc not in _cache:
        f = TEXT / f"{doc}.txt"; _cache[doc] = f.read_text() if f.exists() else ""
    return _cache[doc]

def text_layer_caption_and_section(doc, label):
    """(caption line from the extracted text, last heading before it) for this label, or ('', '')."""
    t = doc_text(doc); rx = label_regex(label)
    if not t or rx is None: return "", ""
    lines = t.split("\n"); heading = ""; cap = ""; last_heading = ""
    for line in lines:
        if line.startswith("#"): last_heading = re.sub(r"^#+\s*", "", line).strip(" _*")
        m = ac.CAP.match(line)
        if m and rx.search(line[:40]):
            body = re.sub(r"[*_|#>⊳]+", " ", line); cap = re.sub(r"\s+", " ", body).strip()[:400]; heading = last_heading; break
    return cap, heading

def citing_sentences(doc, label, caption, limit=2):
    t = doc_text(doc); rx = label_regex(label)
    if not t or rx is None: return []
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S); t = re.sub(r"\s+", " ", t)
    out = []
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", t):
        if not rx.search(s) or len(s) < 25 or "picture text" in s.lower(): continue
        if caption and s[:60].lower() in caption.lower(): continue
        if ac.CAP.match(s): continue
        out.append(s.strip()[:250])
        if len(out) >= limit: break
    return out

def slug(s, k=12): return re.sub(r"[^a-z0-9]+", "", str(s).lower())[:k]
def label_slug(label):
    m = re.match(r"(?i)\s*(fig(?:ure)?|table|tab)\.?\s*([A-Za-z0-9.]+)", label or "")
    return f"{m.group(1).lower()[:3]}{m.group(2).lower().replace('.', '')}" if m else slug(label) or "item"

def fmt_axis(ax):
    name = (ax.get("name") or "").strip(); unit = (ax.get("unit") or "").strip()
    s = name + (f" ({unit})" if unit and unit.lower() not in name.lower() else "")
    if ax.get("range"): s += (", " if s else "") + f"range {ax['range']}"
    return s or "unlabelled"

def chart_lines(ch):
    L = [f"{ch['chart_type']}. x-axis: {fmt_axis(ch['x_axis'])}; y-axis: {fmt_axis(ch['y_axis'])}." + (f" Legend: {', '.join(ch['series'])}." if ch["series"] else "")]
    cats = list(dict.fromkeys(ch["categories"] + [c["category"] for c in ch["grid"]]))
    for cat in cats:
        cells = [c for c in ch["grid"] if c["category"] == cat]
        if not cells: continue
        units_ = {c["unit"].strip() for c in cells}; est = {c["source"] != "printed" for c in cells}
        if len(units_) == 1 and len(est) == 1:   # shared unit and marker once per line
            u = units_.pop(); L.append(f"  {cat}: " + "; ".join(f"{c['series']} {c['value']}" for c in cells) + (f" {u}" if u else "") + (" (e)" if est.pop() else ""))
        else:
            L.append(f"  {cat}: " + "; ".join(f"{c['series']} {c['value']} {c['unit']}".strip() + ("" if c["source"] == "printed" else " (e)") for c in cells))
    return L

def table_rows(t):
    rows = [" | ".join(str(c) for c in r) for r in t["header"]] + [" | ".join(str(c) for c in r) for r in t["rows"]]
    return rows, len(t["header"])

def trunc_tokens(text, n=512):
    ids = enc.encode(text); return text if len(ids) <= n else enc.decode(ids[:n - 3]) + " ..."

def trunc_words(text, budget_tok):
    """Shorten a block to about budget_tok tokens at a word boundary."""
    ids = enc.encode(text)
    if len(ids) <= budget_tok: return text
    cut = enc.decode(ids[:max(budget_tok - 2, 0)]); return cut.rsplit(" ", 1)[0] + " ..."

def assemble(head, core_head, core_lines, optional, note="values"):
    """Values first. head (title, caption) and core (axes line + value lines) are kept, core cut from the end if it alone
    exceeds MAX_TOK. Then optional blocks are added in priority order, each in full if it fits, else shortened to the
    remaining room when at least 40 tokens remain, else dropped. Layout: head, description, summary, core, notes, cites.
    Returns (text, core lines cut)."""
    if DESC_FIRST:   # v4: full description (and the figure summary, when given) ahead of the values, both kept whole
        for k in ("desc", "summ"):
            blk = next((b for kk, b in optional if kk == k and b), "")
            if blk: head = head + [blk]
        optional = [(k, b) for k, b in optional if k not in ("desc", "summ")]
    short_desc = next((b for k, b in optional if k == "desc" and b), "")
    if short_desc: head = head + [trunc_words(short_desc, 70)]   # a short description always stays (scatter and line charts have many points)
    base = head + core_head + core_lines; cut = 0
    while ntok("\n".join(base)) > MAX_TOK and len(core_lines) - cut > 1:
        cut += 1; base = head + core_head + core_lines[:len(core_lines) - cut] + [f"  ... {cut} more {note} not shown (see the figure)"]
    parts = {"desc": "", "summ": "", "notes": "", "cites": ""}
    used = ntok("\n".join(base))
    for key, block in optional:
        if not block: continue
        room = MAX_TOK - used + (ntok(head[-1]) if key == "desc" and short_desc else 0)
        full = ntok(block)
        if full <= room: parts[key] = block; used += full + 1 - (ntok(head[-1]) if key == "desc" and short_desc else 0)
        elif room >= 40 and key != "desc": parts[key] = trunc_words(block, room - 2); used = MAX_TOK
    core_block = base[len(head):]
    head_out = head[:-1] + [parts["desc"]] if short_desc and parts["desc"] else head
    lines = head_out + ([parts["summ"]] if parts["summ"] else []) + core_block + ([parts["notes"]] if parts["notes"] else []) + ([parts["cites"]] if parts["cites"] else [])
    return trunc_tokens("\n".join(lines)), cut

def two_units(head_lines, desc, charts, optional, note="values"):
    """v5: (a) description unit: head, full description, axis lines, notes, cites (cites then notes dropped if over budget);
    (b) values units: head, axis lines, value lines, split into parts of at most MAX_TOK tokens. Returns [(suffix, text, kind)]."""
    axis, vals = [], []
    for ch in charts:
        cl = chart_lines(ch); axis.append(cl[0]); vals += cl[1:]
    out = []
    blocks = {k: b for k, b in optional if b}
    d_lines = head_lines + ([desc] if desc else []) + axis
    if ntok("\n".join(d_lines)) > MAX_TOK: d_lines = [l for l in d_lines if not l.startswith("Figure summary:")]   # the summary is the first thing to go
    for k in ("notes", "cites"):
        if k in blocks and ntok("\n".join(d_lines + [blocks[k]])) <= MAX_TOK: d_lines = d_lines + [blocks[k]]
    out.append(("", trunc_tokens("\n".join(d_lines)), "chart_desc"))
    v_head = [l for l in head_lines if not l.startswith("Figure summary:")] + axis + ["Values read from the figure (e = estimated from the axis, not printed):"]   # the twin carries the summary
    if not vals: return out
    if ntok("\n".join(v_head + vals)) <= MAX_TOK: out.append(("-vals1", "\n".join(v_head + vals), "chart_values")); return out
    parts, start = [], 0
    while start < len(vals):
        keep = len(vals) - start
        while keep > 1 and ntok("\n".join(v_head + vals[start:start + keep])) > MAX_TOK - 25: keep -= 1
        parts.append((start, keep)); start += keep
    for g, (a, keep) in enumerate(parts, 1):
        ph = v_head[:-1] + [f"Values read from the figure (e = estimated from the axis, not printed), part {g} of {len(parts)}: {note} {a + 1} to {a + keep} of {len(vals)}:"]
        out.append((f"-vals{g}", trunc_tokens("\n".join(ph + vals[a:a + keep])), "chart_values"))
    return out

def build():
    I = pd.read_csv(FIG / "checks_haiku_v2_items.csv"); P = pd.read_csv(FIG / "checks_haiku_v2_pages.csv")
    page_file = {(r.doc, int(r.page)): r.file for r in P.itertuples()}
    item_file = {(r.doc, int(r.page), int(r.idx)): (r.file if isinstance(r.file, str) else "", r.flags if isinstance(r.flags, str) else "") for r in I.itertuples()}
    units, ids, stats = [], set(), dict(items=0, skipped_images=0, cut=0, panels=0, tables_split=0)
    last_heading = {}
    for (doc, n), pf in sorted(page_file.items()):
        page = json.load(open(PAGES_DIR / pf)); m = meta.loc[doc] if doc in meta.index else None
        head = f"{m['title']} ({m['year']})" if m is not None else doc
        vis_heading = page.get("section_heading", "") or last_heading.get(doc, ""); last_heading[doc] = vis_heading
        summaries = {re.sub(r"[^a-z0-9]", "", s["label"].lower()): s["summary"] for s in page.get("figure_summaries", [])}
        inv = page["inventory"]; n_panels = {}
        for it in inv: n_panels[it["label"]] = n_panels.get(it["label"], 0) + 1
        # multi-panel figures: try one unit for the whole figure first (caption, summary, every panel's values); split per panel only if it does not fit
        merged_labels = set()
        for label in ([] if TWO_UNITS else [l for l, k in n_panels.items() if k > 1 and l]):
            its = [(i, it) for i, it in enumerate(inv) if it["label"] == label and it["kind"] == "chart_panel"]
            if len(its) != n_panels[label]: continue
            cap_tl, section = text_layer_caption_and_section(doc, label); caption = cap_tl or (its[0][1].get("caption") or "").strip(); section = section or vis_heading
            title_line = f"{label} of {head}, page {n}" + (f", section {section}" if section else "") + "."
            summ = summaries.get(re.sub(r"[^a-z0-9]", "", label.lower()), "")
            core_head, body = [], []
            for i, it in its:
                f, flags = item_file.get((doc, n, i), ("", "")); rec = json.load(open(ITEMS_DIR / f)) if f else None; src = (rec.get("read") if rec else None) or it
                if not src.get("charts"): break
                for ch in src["charts"]:
                    cl = chart_lines(ch); core_head.append(f"Panel {it.get('panel') or ''}: {cl[0]}".replace("Panel : ", "")); body += [f"  [{it.get('panel') or ''}]" + l[2:] if it.get("panel") else l for l in cl[1:]]
            else:
                head_lines = [title_line] + ([caption] if caption else [])
                core_head.append("Values read from the figure (e = estimated from the axis, not printed):")
                summ_line = f"Figure summary: {summ}" if summ else ""
                if ntok("\n".join(head_lines + ([summ_line] if DESC_FIRST and summ_line else []) + core_head + body)) <= MAX_TOK - (0 if DESC_FIRST else 60):   # leave room for at least a short figure summary
                    cites = citing_sentences(doc, label, caption)
                    text, _ = assemble(head_lines, core_head, body, [("summ", summ_line), ("cites", ("Cited in the text: " + " ".join(cites)) if cites else "")])
                    cid = f"{doc}#{label_slug(label)}-p{n}"
                    if cid in ids: cid = cid.replace(f"-p{n}", f"-{its[0][0]}-p{n}")
                    ids.add(cid); units.append(dict(doc_id=doc, chunk_id=cid, heading=f"{label} (page {n})", n_tok=ntok(text), text=text, kind="chart_panel", label=label, panel="all", page=n, flags=";".join(sorted({item_file.get((doc, n, i), ("", ""))[1] for i, _ in its} - {""})), source="crop"))
                    merged_labels.add(label); stats["figures_merged"] = stats.get("figures_merged", 0) + 1
        for i, it in enumerate(inv):
            if it["label"] in merged_labels: stats["items"] += 1; continue
            label = (it.get("label") or "").strip(); panel = (it.get("panel") or "").strip(); kind = it["kind"]
            stats["items"] += 1
            f, flags = item_file.get((doc, n, i), ("", ""))
            rec = json.load(open(ITEMS_DIR / f)) if f else None
            read = rec.get("read") if rec else None; src = read or it
            if kind == "image" and not label and not it.get("caption"): stats["skipped_images"] += 1; continue
            cap_tl, section = text_layer_caption_and_section(doc, label) if label else ("", "")
            caption = cap_tl or (it.get("caption") or "").strip()
            section = section or vis_heading
            name = f"{label or kind.capitalize()}{(' ' + panel) if panel else ''}" if label else f"{kind.capitalize()} ({panel or 'untitled'})"
            title_line = f"{name} of {head}, page {n}" + (f", section {section}" if section else "") + "."
            summ = summaries.get(re.sub(r"[^a-z0-9]", "", label.lower()), "") if label else ""
            desc = (src.get("description") or it.get("description") or "").strip()
            if len(desc.split()) > 110 and not (DESC_FIRST or TWO_UNITS): desc = " ".join(desc.split()[:110]) + " ..."
            notes = (it.get("notes") or "").strip()   # page-read notes (the crop read's notes describe the crop itself)
            cites = citing_sentences(doc, label, caption) if label else []
            optional = [("desc", desc), ("notes", f"Notes: {notes}" if notes else ""), ("cites", ("Cited in the text: " + " ".join(cites)) if cites else "")]
            head_lines = [title_line] + ([caption] if caption and caption.lower() != title_line.lower() else [])
            if summ and n_panels.get(label, 1) > 1: head_lines.append("Figure summary: " + trunc_words(summ, 90))   # split figure: the figure-level summary travels with every panel
            base = f"{doc}#{label_slug(label) if label else kind + str(i)}" + (f"-{slug(panel)}" if panel and n_panels.get(label, 1) > 1 else "")
            heading = f"{name} (page {n})"
            def add(cid, text, extra=None, kind_=None):
                if cid in ids: cid = cid.replace(f"-p{n}", f"-{i}-p{n}")
                text = trunc_tokens(text); ids.add(cid); units.append(dict(doc_id=doc, chunk_id=cid, heading=heading, n_tok=ntok(text), text=text, kind=kind_ or kind, label=label, panel=panel, page=n, flags=flags, source="crop" if read else "page", **(extra or {})))
            if src.get("charts") and TWO_UNITS:
                twin = f"{base}-p{n}"
                if twin in ids: twin = twin.replace(f"-p{n}", f"-{i}-p{n}")
                for sfx, text, k_ in two_units(head_lines, desc, src["charts"], optional):
                    cid = twin if not sfx else twin.replace(f"-p{n}", f"{sfx}-p{n}")
                    add(cid, text, dict(twin=twin), kind_=k_)
                if n_panels.get(label, 1) > 1: stats["panels"] += 1
                stats["two_units"] = stats.get("two_units", 0) + 1
            elif src.get("charts"):
                core_head, body = [], []
                for ch in src["charts"]:
                    cl = chart_lines(ch); core_head.append(cl[0]); body += cl[1:]
                core_head.append("Values read from the figure (e = estimated from the axis, not printed):")
                if n_panels.get(label, 1) > 1: stats["panels"] += 1
                text, cut = assemble(head_lines, core_head, body, optional); stats["cut"] += bool(cut)
                add(f"{base}-p{n}", text)
            elif src.get("tables"):
                t = src["tables"][0]; rows, nh = table_rows(t); hdr = rows[:nh]; body = rows[nh:]
                core_head = ["Table (rows as printed):"] + hdr
                if ntok("\n".join(head_lines + core_head + body)) <= MAX_TOK:
                    text, _ = assemble(head_lines, core_head, body, optional, note="rows"); add(f"{base}-p{n}", text)
                else:   # long table: header + row groups, each its own unit with the same head and optional blocks
                    stats["tables_split"] += 1; g = 1; start = 0
                    while start < len(body):
                        keep = len(body) - start
                        while keep > 1 and ntok("\n".join(head_lines + core_head + body[start:start + keep])) > MAX_TOK - 20: keep -= 1
                        ch_head = [f"Table (rows as printed), part {g}: rows {start + 1} to {start + keep} of {len(body)}:"] + hdr
                        text, _ = assemble(head_lines, ch_head, body[start:start + keep], optional, note="rows")
                        add(f"{base}-r{g}-p{n}", text); start += keep; g += 1
            else:
                labels = src.get("labels") or it.get("labels") or []
                body = [f"  {l['name']}: {l['status']}" if l.get("status") else f"  {l['name']}" for l in labels]
                text, cut = assemble(head_lines, ["Labels read from the item:"] if body else [], body, optional, note="labels"); stats["cut"] += bool(cut)
                add(f"{base}-p{n}", text)
    return units, stats

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "data/chunks/figures_v2.jsonl")); ap.add_argument("--force", action="store_true")
    ap.add_argument("--desc-first", action="store_true", help="v4: full description before the values, never cut; values fill the rest")
    ap.add_argument("--two-units", action="store_true", help="v5: description unit + values unit(s) per chart panel, nothing cut; twin field for the retriever's twin pull")
    a = ap.parse_args(); out = pathlib.Path(a.out); DESC_FIRST = a.desc_first; TWO_UNITS = a.two_units
    if out.exists() and not a.force: sys.exit(f"{out} exists; use --force to replace it (rule: never overwrite index or chunk files by accident)")
    units, stats = build()
    with open(out, "w") as f:
        for u in units: f.write(json.dumps(u) + "\n")
    toks = [u["n_tok"] for u in units]
    print(f"{stats['items']} items -> {len(units)} units ({stats['skipped_images']} unlabelled images skipped, {stats.get('figures_merged', 0)} multi-panel figures as one unit, {stats['panels']} panel units, {stats['tables_split']} long tables split, {stats['cut']} value lists cut); "
          f"tokens median {sorted(toks)[len(toks)//2]}, max {max(toks)}, over 512: {sum(t > 512 for t in toks)} -> {out}")
