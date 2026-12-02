"""Completeness checks on the Haiku vision pass, offline (no API).

Per page (data/figures/pages_haiku_v2/<doc>_p<N>[_r<k>].json) and per item (data/figures/items_haiku_v2/...):
  grid       every series x category of a chart has a cell (checked on the crop read, else the page read)
  ticks      the chart's category labels are found in the page's PDF text layer, where the text layer holds any of them
  count      the page inventory is not smaller than max(captions printed on the page, large embedded images)
  agree      page read vs crop read: chart values differing by more than 10%, table cells differing, label statuses differing
             (recorded, not a re-send trigger)
Caption audit: every "Figure N" / "Table N" caption in the extracted text has an inventory item (scripts/audit_captions.py
machinery; the inventory is written as a pseudo-unit file so the same audit code runs on it).
Re-send versions: a page or item re-read is saved as *_r<k>.json; the version of record is the one with the fewest flags
(ties: the latest). Outputs: data/figures/checks_haiku_v2_items.csv, _pages.csv, resend_haiku_v2.json, caption_audit_haiku_v2.csv.
Usage: vision_checks.py [--quiet]
"""
import argparse, json, pathlib, re, sys
from collections import defaultdict
import fitz, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import audit_captions as ac

ROOT = pathlib.Path(__file__).resolve().parents[1]; FIG = ROOT / "data/figures"
PAGES_DIR = FIG / "pages_haiku_v2"; ITEMS_DIR = FIG / "items_haiku_v2"
TOL = 0.10

def norm(s): return " ".join(re.sub(r"[^a-z0-9.%<>=+\-]+", " ", str(s).lower()).split())
def fnum(s):
    m = re.search(r"-?\d[\d,]*\.?\d*", str(s).replace("−", "-")); return float(m.group(0).replace(",", "")) if m else None

def versions(stem_glob, d):
    """{base: [paths sorted by version]} for files like <base>.json, <base>_r1.json."""
    out = defaultdict(list)
    for f in sorted(d.glob(stem_glob)):
        base = re.sub(r"_r\d+$", "", f.stem); out[base].append(f)
    return out

def grid_check(chart):
    want = {(s, c) for s in chart["series"] for c in chart["categories"]}
    have = {(x["series"], x["category"]) for x in chart["grid"]}
    have_n = {(norm(a), norm(b)) for a, b in have}
    missing = [sc for sc in want if (norm(sc[0]), norm(sc[1])) not in have_n]
    return len(want), len(missing), missing[:6]

def ticks_check(chart, page_text):
    cats = [norm(c) for c in chart["categories"] if norm(c)]
    if not cats: return 0, 0, []
    found = [c for c in cats if c in page_text]
    if len(found) < max(1, len(cats) / 2): return len(cats), 0, []   # text layer does not hold this chart's ticks (raster chart): not checkable
    missing = [c for c in cats if c not in found]
    return len(cats), len(missing), missing[:6]

def page_caption_count(pg_text_lines):
    n = 0; seen = set()
    for line in pg_text_lines:
        m = ac.CAP.match(line)
        if m:
            key = (ac.kind_of(m.group(1)), ac.norm_ident(m.group(2)))
            if key not in seen: seen.add(key); n += 1
    return n, seen

def big_images(pg):
    A = pg.rect.width * pg.rect.height; n = 0
    for im in pg.get_images(full=True):
        try:
            r = pg.get_image_bbox(im)
            if r.width * r.height > 0.08 * A: n += 1
        except Exception: pass
    return n

def axis_span(chart):
    """Length of the y-axis range as printed ("0 to 8" -> 8); 0 when unknown."""
    nums = [fnum(t) for t in re.split(r"\s+to\s+|-|–", str(chart.get("y_axis", {}).get("range", ""))) if fnum(t) is not None]
    return abs(nums[-1] - nums[0]) if len(nums) >= 2 else 0

def agree_check(page_item, crop_item):
    """Disagreements between the page read and the crop read of the same item."""
    d = dict(values=0, values_n=0, cells=0, cells_n=0, labels=0, labels_n=0)
    pc = {(norm(x["series"]), norm(x["category"])): fnum(x["value"]) for ch in page_item.get("charts", []) for x in ch["grid"]}
    for ch in crop_item.get("charts", []):
        span = axis_span(ch)
        for x in ch["grid"]:
            k = (norm(x["series"]), norm(x["category"])); v = fnum(x["value"])
            if k in pc and v is not None and pc[k] is not None:
                d["values_n"] += 1
                if abs(v - pc[k]) > max(TOL * abs(pc[k]), 0.02 * span): d["values"] += 1
    if page_item.get("tables") and crop_item.get("tables"):
        pr = page_item["tables"][0]["rows"]; cr = crop_item["tables"][0]["rows"]
        for i in range(min(len(pr), len(cr))):
            for j in range(min(len(pr[i]), len(cr[i]))):
                d["cells_n"] += 1
                if norm(pr[i][j]) != norm(cr[i][j]): d["cells"] += 1
    pl = {norm(l["name"]): norm(l["status"]) for l in page_item.get("labels", [])}
    for l in crop_item.get("labels", []):
        k = norm(l["name"])
        if k in pl: d["labels_n"] += 1; d["labels"] += int(pl[k] != norm(l["status"]))
    return d

def run(quiet=False):
    page_rows, item_rows, pseudo_units = [], [], []
    pv = versions("*.json", PAGES_DIR); iv = versions("*.json", ITEMS_DIR)
    docs_cache = {}
    for base, files in sorted(pv.items()):
        m = re.match(r"(.+)_p(\d+)$", base); doc, n = m.group(1), int(m.group(2))
        if doc not in docs_cache: docs_cache[doc] = fitz.open(ROOT / "data/corpus" / f"{doc}.pdf")
        pg = docs_cache[doc][n - 1]; raw = pg.get_text(); text = norm(raw); lines = raw.split("\n")
        ncap, caps = page_caption_count(lines); nimg = big_images(pg)
        best = None
        for f in files:
            rec = json.load(open(f)); inv = rec.get("inventory", [])
            flags = []
            if len(inv) < max(ncap, nimg): flags.append("count")   # a captioned raster figure is one caption AND one image: not additive
            cand = dict(doc=doc, page=n, file=f.name, items=len(inv), captions_on_page=ncap, big_images=nimg, flags=";".join(flags), nflags=len(flags), rec=rec)
            if best is None or cand["nflags"] <= best["nflags"]: best = cand
        rec = best.pop("rec"); page_rows.append(best)
        for i, it in enumerate(rec["inventory"]):
            pseudo_units.append(dict(doc_id=doc, chunk_id=f"{doc}#{i}-p{n}", heading=f"{it['label']} (page {n})"))
            ibase_prefix = f"{doc}_p{n}_i{i}_"
            ifiles = [f for b, fs in iv.items() if b.startswith(ibase_prefix) for f in fs]
            ibest = None
            for f in ifiles or [None]:
                irec = json.load(open(f)) if f else None
                read = irec.get("read") if irec else None
                src = read if read else it
                flags = []; gw = gm = tw = tm = 0; gmiss = tmiss = []
                for ch in src.get("charts", []):
                    w, mi, ms = grid_check(ch); gw += w; gm += mi; gmiss += ms
                    w, mi, ms = ticks_check(ch, text); tw += w; tm += mi; tmiss += ms
                if gm: flags.append("grid")
                if tm: flags.append("ticks")
                if irec and "error" in irec: flags.append("nocrop")
                if not irec: flags.append("noitem")
                ag = agree_check(it, read) if read else {}
                cand = dict(doc=doc, page=n, idx=i, label=it["label"], panel=it.get("panel", ""), kind=it["kind"], file=f.name if f else "",
                            source="crop" if read else "page", grid_cells=gw, grid_missing=gm, grid_missing_eg=str(gmiss), ticks=tw, ticks_missing=tm, ticks_missing_eg=str(tmiss),
                            flags=";".join(flags), nflags=len(flags), **{f"agree_{k}": v for k, v in ag.items()},
                            out_tokens=irec["usage"]["output"] if irec and "usage" in irec else None)
                if ibest is None or cand["nflags"] <= ibest["nflags"]: ibest = cand
            item_rows.append(ibest)
    P = pd.DataFrame(page_rows); I = pd.DataFrame(item_rows)
    P.to_csv(FIG / "checks_haiku_v2_pages.csv", index=False); I.to_csv(FIG / "checks_haiku_v2_items.csv", index=False)
    pu = ROOT / "data/eval/figures/inventory_units_haiku_v2.jsonl"
    pu.write_text("".join(json.dumps(u) + "\n" for u in pseudo_units))
    done_docs = set(P.doc) if len(P) else set()
    A = ac.audit(pu, tag="haiku_v2", pages=True, quiet=True); A = A[A.doc.isin(done_docs)]
    miss = A[~A.has_unit]
    resend = dict(pages=sorted({(r.doc, int(r.page)) for r in P[P.nflags > 0].itertuples()} | {(r.doc, int(r.page)) for r in miss.itertuples() if r.page != ""}),
                  items=sorted({(r.doc, int(r.page), int(r.idx)) for r in I[I["flags"].str.contains("grid|ticks|noitem", na=False)].itertuples()} if len(I) else []))
    (FIG / "resend_haiku_v2.json").write_text(json.dumps(resend, indent=1))
    if not quiet:
        print(f"Pages checked: {len(P)} ({len(done_docs)} papers); items: {len(I)}")
        if len(P): print(f"  count flag (inventory < captions + big images): {int((P.nflags > 0).sum())} pages")
        if len(I):
            print(f"  grid incomplete: {int((I.grid_missing > 0).sum())} of {int((I.grid_cells > 0).sum())} charts; ticks mismatch: {int((I.ticks_missing > 0).sum())} of {int((I.ticks > 0).sum())} charts with checkable ticks")
            print(f"  no crop read: {int(I["flags"].str.contains('noitem|nocrop', na=False).sum())} items")
            print(f"  page-vs-crop disagreement: values {int(I.agree_values.sum())} of {int(I.agree_values_n.sum())}; table cells {int(I.agree_cells.sum())} of {int(I.agree_cells_n.sum())}; label statuses {int(I.agree_labels.sum())} of {int(I.agree_labels_n.sum())}")
            print(f"  largest crop-read output: {int(I.out_tokens.max())} tokens")
        for kind, name in (("fig", "figures"), ("tab", "tables")):
            s = A[A.kind == kind]; print(f"  caption audit {name:8s}: {int(s.has_unit.sum())} of {len(s)} captions have an inventory item" + (f" ({s.has_unit.mean():.1%})" if len(s) else ""))
        print(f"  re-send list: {len(resend['pages'])} pages, {len(resend['items'])} items -> data/figures/resend_haiku_v2.json")
    return P, I, A, resend

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quiet", action="store_true"); a = ap.parse_args()
    run(a.quiet)
